"""
Regression tests for declarative PedLex Construction Sense Whitelist and physical sense gates.
Ensures polysemous headwords only trigger syntactic construction subcategories (e.g. mandative subjunctive,
gerund-only complements, tough-movement) when locked to their attested senses.
"""

import json
from pathlib import Path

import pytest
from librarian.linguistics import LinguisticEngine as LE


def test_is_cxn_subcat_allowed_for_sense():
    # suggest: Sense 0 is proposal/advice, Sense 1 is epistemic ("evidence suggests")
    assert LE.is_cxn_subcat_allowed_for_sense("suggest", "V_MANDATIVE_SUBJ", 0) is True
    assert LE.is_cxn_subcat_allowed_for_sense("suggest", "V_MANDATIVE_SUBJ", 1) is False
    assert LE.is_cxn_subcat_allowed_for_sense("suggest", "V_GERUND_ONLY", 0) is True
    assert LE.is_cxn_subcat_allowed_for_sense("suggest", "V_GERUND_ONLY", 1) is False

    # insist: Sense 0 is demand (OALD), Sense 1 is factual assertion
    assert LE.is_cxn_subcat_allowed_for_sense("insist", "V_MANDATIVE_SUBJ", 0) is True
    assert LE.is_cxn_subcat_allowed_for_sense("insist", "V_MANDATIVE_SUBJ", 1) is False

    # resist: Sense 0 is oppose/stop (resist doing), Sense 1 is fight back with force (resist arrest)
    assert LE.is_cxn_subcat_allowed_for_sense("resist", "V_GERUND_ONLY", 0) is True
    assert LE.is_cxn_subcat_allowed_for_sense("resist", "V_GERUND_ONLY", 1) is False

    # hard: Sense 0 is difficult (tough-movement), Sense 5 is physical firmness
    assert LE.is_cxn_subcat_allowed_for_sense("hard", "ADJ_TOUGH_BOTH", 0) is True
    assert LE.is_cxn_subcat_allowed_for_sense("hard", "ADJ_TOUGH_BOTH", 5) is False


def test_get_word_cxn_specs_with_sense_idx():
    if not LE._ensure_ldoce_conn():
        pytest.skip("pedlex.db disabled or missing")
    specs_s0 = LE.get_word_cxn_specs("suggest", pos="verb", sense_idx=0)
    subcats_s0 = {s["subcat_group"] for s in specs_s0}
    assert "V_MANDATIVE_SUBJ" in subcats_s0
    assert "V_GERUND_ONLY" in subcats_s0

    specs_s1 = LE.get_word_cxn_specs("suggest", pos="verb", sense_idx=1)
    subcats_s1 = {s["subcat_group"] for s in specs_s1}
    assert "V_MANDATIVE_SUBJ" not in subcats_s1
    assert "V_GERUND_ONLY" not in subcats_s1


def test_build_precomputed_target_skeletons_sense_isolation():
    # suggest Sense 1: should generate an epistemic frame, NOT a subjunctive frame
    items = [{"word": "suggest", "sense_idx": 1, "part_of_speech": "verb"}]
    skeletons = LE.build_precomputed_target_skeletons(items, target_count=1)
    assert len(skeletons) == 1
    skel = skeletons[0]
    frame = skel.get("cloze_slot_frame") or ""
    # Should not be forced into "that sb (should) do sth"
    assert "that sb (should)" not in frame
    assert "committee review" not in frame

    # resist Sense 2: should not force gerund frame
    items_resist = [{"word": "resist", "sense_idx": 2, "part_of_speech": "verb"}]
    skeletons_resist = LE.build_precomputed_target_skeletons(items_resist, target_count=1)
    assert len(skeletons_resist) == 1
    skel_r = skeletons_resist[0]
    frame_r = skel_r.get("cloze_slot_frame") or ""
    assert "V-ing" not in frame_r
    assert "working" not in frame_r


def test_whitelist_entries_valid_against_pedlex():
    LE._PEDLEX_CXN_SENSE_WHITELIST = None
    wl_path = Path(__file__).resolve().parent.parent / "librarian" / "data" / "pedlex_cxn_sense_whitelist.json"
    wl = json.loads(wl_path.read_text(encoding="utf-8"))["words"]

    assert "demand" in wl
    assert "N_SHELL_TO_DO" not in wl["demand"]
    assert wl["demand"].get("V_INF_ONLY") == [3]
    assert wl["agree"].get("V_INF_ONLY") == [2, 3]
    assert wl["admit"].get("V_OBJ_PREP_TO") == [2, 3]
    assert wl["admit"].get("V_OBJ_PREP_INTO") == [2, 3]

    if not LE._ensure_ldoce_conn():
        pytest.skip("pedlex.db disabled or missing")

    for w, subcats in wl.items():
        entry = LE.get_ldoce_entry(w)
        assert entry is not None, f"Missing pedlex entry for whitelisted word '{w}'"
        senses = entry.get("senses") or []
        for subcat, indices in subcats.items():
            expected_pos = (
                "verb" if subcat.startswith("V_")
                else "noun" if subcat.startswith("N_")
                else "adj" if subcat.startswith("ADJ_")
                else "adv" if subcat.startswith("ADV_")
                else None
            )
            for idx in indices:
                assert 0 <= idx < len(senses), f"{w}.{subcat} index {idx} out of range (len={len(senses)})"
                pos = (senses[idx].get("pos") or "").lower()
                if expected_pos and pos:
                    assert expected_pos in pos, (
                        f"{w}.{subcat}[{idx}] POS mismatch: expected {expected_pos}, got {pos}"
                    )


def test_sense_evidence_gate_blocks_broadcast_pollution():
    from librarian.linguistics_core.pedlex_cxn_traps import check_sense_subcat_evidence

    assert check_sense_subcat_evidence(
        "V_INF_ONLY",
        {"pos": "verb", "patterns": ["afford protection"], "grammar": ""},
    ) is False
    assert check_sense_subcat_evidence(
        "V_INF_ONLY",
        {"pos": "verb", "patterns": ["refuse to do something"], "grammar": ""},
    ) is True
    assert check_sense_subcat_evidence(
        "N_SHELL_OF_DOING",
        {"pos": "noun", "patterns": ["fear of something"], "grammar": ""},
    ) is False
    assert check_sense_subcat_evidence(
        "N_SHELL_OF_DOING",
        {"pos": "noun", "patterns": ["fear of doing something"], "grammar": ""},
    ) is True

    if not LE._ensure_ldoce_conn():
        pytest.skip("pedlex.db disabled or missing")

    # Unwhitelisted broadcast-polluted rows must be blocked (aligned to OALD indices)
    assert LE.is_cxn_subcat_allowed_for_sense("afford", "V_INF_ONLY", 2) is False
    assert LE.is_cxn_subcat_allowed_for_sense("ability", "N_SHELL_TO_DO", 1) is False
    assert LE.is_cxn_subcat_allowed_for_sense("assumption", "N_SHELL_THAT_ONLY", 1) is False
    assert LE.is_cxn_subcat_allowed_for_sense("appreciate", "V_GERUND_ONLY", 0) is False
    assert LE.get_word_cxn_specs("afford", pos="verb", sense_idx=2) == []
    assert LE.get_word_cxn_specs("ability", pos="noun", sense_idx=1) == []

    # device: concrete machine sense 0 blocked, scheming/plan sense 4 allowed (OALD)
    assert LE.is_cxn_subcat_allowed_for_sense("device", "N_SHELL_TO_DO", 0) is False
    assert LE.is_cxn_subcat_allowed_for_sense("device", "N_SHELL_TO_DO", 4) is True
    assert LE.get_word_cxn_specs("device", pos="noun", sense_idx=0) == []
    assert {sp["subcat_group"] for sp in LE.get_word_cxn_specs("device", pos="noun", sense_idx=4)} == {"N_SHELL_TO_DO"}


def test_v_inf_only_requires_quote_evidence():
    if not LE._ensure_ldoce_conn():
        pytest.skip("pedlex.db disabled or missing")

    # Under OALD 10 Pure 4-Tier, `refuse` S0 explicitly lists `refuse to do something` first,
    # so the blueprint validly projects `... ____ to [verb]` (`anchor_type == "to_inf"`).
    items = [{
        "word": "refuse",
        "sense_idx": 0,
        "part_of_speech": "verb",
        "quote": "She refused the offer politely.",
    }]
    skeletons = LE.build_precomputed_target_skeletons(items, target_count=1)
    assert len(skeletons) == 1
    skel = skeletons[0]
    assert skel.get("cloze_slot_frame") is not None
    assert "____" in skel["cloze_slot_frame"]
