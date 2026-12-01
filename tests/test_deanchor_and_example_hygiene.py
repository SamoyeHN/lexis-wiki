"""Unit tests for upstream clean example hygiene, slot-masking de-anchoring, and trigger-driven expansion."""

from librarian.processor_core.quiz_prompt_context import _deanchor_complete_stem_frame


def test_strip_spoken_discourse_opener():
    frame, note = _deanchor_complete_stem_frame(
        "Anyway, we're here for the ____ future and I've been given the job of furnishing the hotel.",
        cefr_level="C1",
    )
    assert frame.startswith("We're here for the ____ future")
    assert note is None


def test_mask_gpe_entity():
    frame, note = _deanchor_complete_stem_frame(
        "He was instructed to negotiate a(n) ____ with Thailand.",
        cefr_level="C1",
    )
    assert frame == "He was instructed to negotiate a(n) ____ with a neighboring country."
    assert "[" not in frame
    assert note is not None and "CEFR C1 Context Expansion" in note


def test_mask_org_with_possessive():
    frame, _ = _deanchor_complete_stem_frame(
        "They are demanding an end to the Communist Party's ____ of power.",
        cefr_level="C1",
    )
    assert "to the organization's ____ of power." in frame
    assert "Communist Party" not in frame
    assert "[" not in frame


def test_mask_historical_year():
    frame, note = _deanchor_complete_stem_frame(
        "____ education was introduced in 1870.",
        cefr_level="B2",
    )
    assert frame == "____ education was introduced in that era."
    assert "[" not in frame
    assert note is not None and "CEFR B2 Context Expansion" in note


def test_short_stem_triggers_c1_expansion_long_stem_does_not():
    short_frame, short_note = _deanchor_complete_stem_frame(
        "Melt a ____ of butter in your frying-pan.",
        cefr_level="C1",
    )
    assert short_frame == "Melt a ____ of butter in your frying-pan."
    assert short_note is not None and "CEFR C1 Context Expansion" in short_note

    long_frame, long_note = _deanchor_complete_stem_frame(
        "Substantial amounts have been earmarked for energy - mainly to a new agency for energy management and the ____ energy agency.",
        cefr_level="C1",
    )
    assert long_note is None


def test_partial_frame_is_untouched():
    partial = "... negotiated a(n) ____ with Siam"
    frame, note = _deanchor_complete_stem_frame(partial, cefr_level="C1")
    assert frame == partial
    assert note is None
