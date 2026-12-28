# -*- coding: utf-8 -*-
"""0-token stress test suite for LexicalDistractorProposer JSON salvage, chunk resilience, and symbolic gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from librarian.linguistics import LinguisticEngine as LE
from librarian.linguistics_core.lexical_distractor_proposer import LexicalDistractorProposer

PEDLEX_DB = Path(__file__).resolve().parent.parent / "librarian" / "data" / "pedlex.db"

pytestmark = pytest.mark.skipif(not PEDLEX_DB.exists(), reason="pedlex.db not available")


def _make_skel(
    target_word: str,
    pos: str,
    frame: str,
    definition: str,
    options: List[str],
    *,
    base_headword: str = "",
    verb_form_tag: str = "",
    anchor: str = "",
    anchor_type: str = "",
    inflection: str = "",
) -> Dict[str, Any]:
    return {
        "target_word": target_word,
        "base_headword": base_headword or target_word,
        "part_of_speech": pos,
        "cloze_slot_frame": frame,
        "definition": definition,
        "prescribed_options": list(options),
        "correct_answer_index": options.index(target_word),
        "distractor_mechanisms": {o: "oxford_topic" for o in options if o != target_word},
        "verb_form_tag": verb_form_tag,
        "context_anchor": anchor or None,
        "anchor_type": anchor_type or None,
        "inflection": inflection,
    }


def test_stress_json_truncation_and_malformed_salvage():
    parse = LexicalDistractorProposer._parse_or_salvage_json

    # 1. Clean JSON
    clean = json.dumps(
        {
            "items": [
                {"id": 1, "siblings": [{"word": "calm", "role": "opposite"}]},
            ]
        }
    )
    assert len(parse(clean)["items"]) == 1

    # 2. Markdown fence wrapped JSON
    fenced = f"```json\n{clean}\n```"
    assert len(parse(fenced)["items"]) == 1

    # 3. Leading <think>...</think> reasoning block + JSON
    thought = f"<think>Let me pick opposites carefully: {{\"fake\": 1}}</think>\n{clean}"
    assert len(parse(thought)["items"]) == 1

    # 4. Truncated mid-item after 1, 2, or 3 complete items
    full_items = [
        {"id": i, "siblings": [{"word": f"opt{i}a", "role": "opposite"}, {"word": f"opt{i}b", "role": "orthogonal"}]}
        for i in range(1, 5)
    ]
    for keep_n in (1, 2, 3):
        prefix = json.dumps({"items": full_items[:keep_n]})[:-2]  # strip closing ]}
        truncated = prefix + ', {"id": 99, "siblings": [{"word": "cut_off", "ro'
        res = parse(truncated)
        assert len(res["items"]) == keep_n, f"Expected {keep_n} salvaged items, got {res}"
        assert [r["id"] for r in res["items"]] == list(range(1, keep_n + 1))

    # 5. Truncated inside a string containing escaped quotes / braces
    tricky = '{"items": [{"id": 1, "siblings": [{"word": "calm", "role": "opposite"}]}, {"id": 2, "note": "bad \\" { quote'
    res_tricky = parse(tricky)
    assert len(res_tricky["items"]) == 1 and res_tricky["items"][0]["id"] == 1

    # 6. Completely empty and prose-only garbage must raise JSONDecodeError cleanly
    for bad in ("", "   \n  ", "Sorry, I cannot fulfill that request.", "{broken"):
        with pytest.raises((json.JSONDecodeError, ValueError)):
            parse(bad)


def test_stress_chunking_and_partial_chunk_failure_resilience():
    words = [
        ("table", "noun", "... a wooden ____", "a piece of furniture with a flat top", ["table", "lamp", "sofa", "rug"]),
        ("river", "noun", "... crossed the ____", "a natural flow of water", ["river", "lake", "pond", "pool"]),
        ("bridge", "noun", "... built a ____", "a structure over a river", ["bridge", "tower", "wall", "gate"]),
        ("window", "noun", "... opened the ____", "an opening in a wall", ["window", "door", "roof", "floor"]),
        ("garden", "noun", "... walked in the ____", "a piece of ground for plants", ["garden", "yard", "park", "field"]),
        ("silver", "noun", "... polished the ____", "a shiny grey metal", ["silver", "gold", "iron", "lead"]),
        ("winter", "noun", "... during the ____", "the coldest season", ["winter", "spring", "summer", "autumn"]),
        ("letter", "noun", "... wrote a ____", "a written message", ["letter", "note", "card", "list"]),
        ("mirror", "noun", "... looked in the ____", "a glass that reflects", ["mirror", "clock", "frame", "glass"]),
        ("bottle", "noun", "... filled the ____", "a glass container", ["bottle", "cup", "bowl", "plate"]),
        ("planet", "noun", "... studied the ____", "a large round object in space", ["planet", "star", "moon", "comet"]),
        ("forest", "noun", "... explored the ____", "a large area of trees", ["forest", "desert", "valley", "island"]),
    ]
    skeletons = [_make_skel(w, pos, fr, df, opts) for w, pos, fr, df, opts in words]
    proposer = LexicalDistractorProposer(LE)

    chunk_sizes: List[int] = []
    call_idx = 0

    unique_mock_dists = {
        "table": [("desk", "opposite"), ("shelf", "opposite"), ("bench", "orthogonal")],
        "river": [("mountain", "opposite"), ("cliff", "opposite"), ("valley", "orthogonal")],
        "bridge": [("tunnel", "opposite"), ("tower", "opposite"), ("harbour", "orthogonal")],
        "window": [("door", "opposite"), ("gate", "opposite"), ("curtain", "orthogonal")],
        "garden": [("kitchen", "opposite"), ("garage", "opposite"), ("basement", "orthogonal")],
        "silver": [("gold", "opposite"), ("copper", "opposite"), ("bronze", "orthogonal")],
        "winter": [("summer", "opposite"), ("spring", "opposite"), ("autumn", "orthogonal")],
        "letter": [("diary", "opposite"), ("poster", "opposite"), ("ticket", "orthogonal")],
        "mirror": [("painting", "opposite"), ("statue", "opposite"), ("carpet", "orthogonal")],
        "bottle": [("jar", "opposite"), ("bucket", "opposite"), ("kettle", "orthogonal")],
        "planet": [("ocean", "opposite"), ("glacier", "opposite"), ("volcano", "orthogonal")],
        "forest": [("desert", "opposite"), ("island", "opposite"), ("valley", "orthogonal")],
    }

    def fake_call_llm(chunk: List[Dict[str, Any]], *, passage_level: Any = None, **_kw) -> Dict[str, Any]:
        nonlocal call_idx
        call_idx += 1
        chunk_sizes.append(len(chunk))
        if call_idx == 2:
            # Simulate Mistral empty-response chunk failure
            raise json.JSONDecodeError("Expecting value", "", 0)
        return {
            "items": [
                {
                    "id": item["id"],
                    "siblings": [
                        {"word": w, "role": r}
                        for w, r in unique_mock_dists[item["target_word"]]
                    ],
                }
                for item in chunk
            ]
        }

    proposer._call_llm = fake_call_llm  # type: ignore[method-assign]
    updated = proposer.propose_for_skeletons(skeletons, passage_level="B1", enabled=True)

    assert chunk_sizes == [10, 2], f"Expected chunk sizes [10, 2], got {chunk_sizes}"
    assert updated >= 10, f"Expected >=10 updated items (chunk 1 + any symbolic rescue), got {updated} (stats={proposer.last_stats})"
    assert proposer.last_stats["status"] == "partial" or "degraded" in str(proposer.last_stats.get("status"))
    for sk in skeletons:
        opts = sk["prescribed_options"]
        assert len(opts) == 4 and len({o.lower() for o in opts}) == 4, (sk["target_word"], opts)
        assert sk["target_word"] in opts


def test_stress_proposer_symbolic_gates_adversarial_candidates():
    skeletons = [
        # 1. A2 adj: synonym (furious), C2 excess (incandescent), same-family (anger), echo (angry)
        _make_skel(
            "angry",
            "adj",
            "... looked ____",
            "having strong feelings of annoyance",
            ["angry", "sad", "tired", "bored"],
        ),
        # 2. Plural countable noun: uncountable (furniture, information), wrong POS (quickly)
        _make_skel(
            "bridges",
            "noun",
            "... several ____",
            "structures built over rivers or roads",
            ["bridges", "roads", "paths", "gates"],
            base_headword="bridge",
            inflection="plural noun",
        ),
        # 3. Past-tense verb: wrong POS (quietly) + valid verbs in base/past form
        _make_skel(
            "repaired",
            "verb",
            "... ____ the machine",
            "to fix something that is broken",
            ["repaired", "built", "moved", "painted"],
            base_headword="repair",
            verb_form_tag="VBD",
            inflection="past tense",
        ),
        # 4. US-spelled candidate ('color') normalization check
        _make_skel(
            "shape",
            "noun",
            "... the ____ of the box",
            "the form of the outer edges or surfaces of something",
            ["shape", "size", "weight", "length"],
        ),
    ]

    proposer = LexicalDistractorProposer(LE)

    def fake_call_llm(chunk: List[Dict[str, Any]], *, passage_level: Any = None, **_kw) -> Dict[str, Any]:
        payload_by_word = {
            "angry": [
                {"word": "furious", "role": "opposite"},       # 1-hop synonym -> REJECT
                {"word": "incandescent", "role": "opposite"},  # C2 excess -> REJECT
                {"word": "anger", "role": "orthogonal"},       # same family -> REJECT
                {"word": "angry", "role": "opposite"},         # target echo -> REJECT
                {"word": "calm", "role": "opposite"},          # VALID
                {"word": "polite", "role": "opposite"},        # VALID
                {"word": "cheerful", "role": "orthogonal"},    # VALID
            ],
            "bridges": [
                {"word": "furniture", "role": "opposite"},     # uncountable -> REJECT
                {"word": "information", "role": "orthogonal"}, # uncountable -> REJECT
                {"word": "quickly", "role": "orthogonal"},     # wrong POS -> REJECT
                {"word": "tunnel", "role": "opposite"},        # VALID -> pluralized
                {"word": "tower", "role": "opposite"},         # VALID -> pluralized
                {"word": "harbour", "role": "orthogonal"},     # VALID -> pluralized
            ],
            "repaired": [
                {"word": "quietly", "role": "orthogonal"},     # wrong POS -> REJECT
                {"word": "damage", "role": "opposite"},        # VALID -> VBD
                {"word": "ignore", "role": "opposite"},        # VALID -> VBD
                {"word": "abandon", "role": "orthogonal"},     # VALID -> VBD
            ],
            "shape": [
                {"word": "color", "role": "orthogonal"},       # US spelling -> UK 'colour'
                {"word": "texture", "role": "orthogonal"},     # VALID
                {"word": "depth", "role": "opposite"},         # VALID
            ],
        }
        return {
            "items": [
                {"id": item["id"], "siblings": payload_by_word[item["target_word"]]}
                for item in chunk
            ]
        }

    proposer._call_llm = fake_call_llm  # type: ignore[method-assign]
    proposer.propose_for_skeletons(skeletons, passage_level="B1", enabled=True)

    sk_angry, sk_bridges, sk_repaired, sk_shape = skeletons

    opts_angry = {o.lower() for o in sk_angry["prescribed_options"]}
    assert not (opts_angry & {"furious", "incandescent", "anger"}), opts_angry
    assert "angry" in opts_angry and len(opts_angry) == 4
    assert {"calm", "polite"}.issubset(opts_angry), opts_angry

    opts_bridges = {o.lower() for o in sk_bridges["prescribed_options"]}
    assert not (opts_bridges & {"furniture", "information", "quickly"}), opts_bridges
    assert "bridges" in opts_bridges and len(opts_bridges) == 4
    assert all(o.endswith("s") for o in opts_bridges), opts_bridges

    opts_repaired = {o.lower() for o in sk_repaired["prescribed_options"]}
    assert "quietly" not in opts_repaired, opts_repaired
    assert "repaired" in opts_repaired and len(opts_repaired) == 4
    assert all(o.endswith("ed") or o in {"built", "moved", "painted"} for o in opts_repaired), opts_repaired

    opts_shape = {o.lower() for o in sk_shape["prescribed_options"]}
    assert "shape" in opts_shape and len(opts_shape) == 4
    assert "color" not in opts_shape, f"Expected US spelling normalized to UK 'colour', got {opts_shape}"
