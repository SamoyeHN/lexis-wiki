"""Unit tests for Milestone 3: Collocation Example WSD Alignment and 200-item Gold Set."""

from __future__ import annotations

import json
from pathlib import Path

from librarian.linguistics import LinguisticEngine


def test_collocation_wsd_gold_200_fixture_exists():
    gold_path = Path(__file__).resolve().parent / "fixtures" / "collocation_wsd_gold_200.json"
    assert gold_path.exists()
    data = json.loads(gold_path.read_text(encoding="utf-8"))
    assert len(data) == 200
    tiers = {item["tier"] for item in data}
    assert tiers == {"low", "medium", "high"}


def test_conviction_and_appeal_collocations_aligned_in_place():
    conv = LinguisticEngine.get_ldoce_entry("conviction")
    assert conv is not None
    conv_items = {}
    for items in (conv.get("collocations") or {}).values():
        for it in items:
            conv_items[it.get("collocation", "").lower()] = it

    assert conv_items["criminal"]["sense_idx"] == 2
    assert conv_items["criminal"]["align_status"] == "verified"
    assert conv_items["previous"]["sense_idx"] == 2
    assert conv_items["deep"]["sense_idx"] == 0
    assert conv_items["strong"]["sense_idx"] == 0

    app = LinguisticEngine.get_ldoce_entry("appeal")
    assert app is not None
    app_items = {}
    for items in (app.get("collocations") or {}).values():
        for it in items:
            app_items[it.get("collocation", "").lower()] = it
    for it in (app.get("cross_collocations") or []):
        app_items[it.get("collocation", "").lower()] = it

    assert app_items["wide"]["sense_idx"] == 3
    assert app_items["file"]["sense_idx"] == 2
    assert app_items["appeal to an audience"]["sense_idx"] == 6


def test_pos_and_transitivity_hard_elimination():
    frown = LinguisticEngine.get_ldoce_entry("frown")
    assert frown is not None
    frown_items = {
        it.get("collocation", "").lower(): it
        for items in (frown.get("collocations") or {}).values()
        for it in items
    }
    for it in (frown.get("cross_collocations") or []):
        frown_items[it.get("collocation", "").lower()] = it
    assert frown_items["wear a smile/frown/grin etc"]["sense_idx"] == 1
    assert frown_items["wear a smile/frown/grin etc"]["align_source"] == "wsd_pos_mono"

    confer = LinguisticEngine.get_ldoce_entry("confer")
    assert confer is not None
    confer_nouns = {it.get("collocation", "").lower(): it for it in (confer.get("collocations") or {}).get("nouns", [])}
    assert confer_nouns["power"]["sense_idx"] == 1
    assert confer_nouns["power"]["align_source"] == "wsd_transitivity"


def test_monosemous_locked_and_no_example_quarantined():
    hosp = LinguisticEngine.get_ldoce_entry("hospital")
    assert hosp is not None
    all_hosp = [
        it
        for items in (hosp.get("collocations") or {}).values()
        for it in items
    ] + list(hosp.get("cross_collocations") or [])
    assert all_hosp
    for it in all_hosp:
        assert it.get("sense_idx") == 0
        assert it.get("align_status") == "verified"

    # Any example-less polysemous collocation must NOT be marked verified unless explicitly anchored
    app = LinguisticEngine.get_ldoce_entry("appeal")
    for items in (app.get("collocations") or {}).values():
        for it in items:
            if not (it.get("example") or "").strip() and it.get("align_source") != "explicit":
                assert it.get("align_status") != "verified"
