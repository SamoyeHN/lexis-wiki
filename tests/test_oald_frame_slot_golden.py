# -*- coding: utf-8 -*-
"""0-token golden regression suite for Pure OALD 4-Tier slot frame projection across POS."""

import re
import sqlite3
from pathlib import Path
import pytest

from librarian.config import config
from librarian.linguistics import LinguisticEngine as LE
from librarian.linguistics_core.slot_frame import SlotFrame

PEDLEX_DB = Path(__file__).resolve().parent.parent / "librarian" / "data" / "pedlex.db"

pytestmark = pytest.mark.skipif(not PEDLEX_DB.exists(), reason="pedlex.db not available")


def _disable_llm(monkeypatch):
    orig_get = config.get
    monkeypatch.setattr(
        config,
        "get",
        lambda k, default=None: False
        if k
        in (
            "enable_llm_lexical_distractors",
            "enable_llm_distractor_rerank",
            "enable_llm_vocab_selection",
            "enable_llm_disambiguation",
        )
        else orig_get(k, default),
    )


def _assert_universal_frame_invariants(word: str, surface: str | None):
    if surface is None:
        return
    assert surface.count("____") == 1, f"{word}: expected exactly 1 blank, got {surface!r}"
    assert "[[" not in surface and "]]" not in surface, f"{word}: double brackets leaked in {surface!r}"
    assert surface.count("[") == surface.count("]"), f"{word}: unbalanced brackets in {surface!r}"
    non_blank = re.sub(r"_{2,}", " ", surface).lower()
    assert not re.search(rf"\b{re.escape(word.lower())}\b", non_blank), (
        f"{word}: target leaked outside blank in {surface!r}"
    )


# (word, pos, quote, cefr, predicate_fn(surface))
GOLDEN_CASES = [
    # --- Verbs ---
    (
        "communicate",
        "verb",
        "People use apps to communicate with friends around the world.",
        "A2",
        lambda f: f == "... ____ with [someone/something]",
    ),
    (
        "join",
        "verb",
        "You can join the two pieces of string together.",
        "A1",
        lambda f: f is not None and f.startswith("... ____") and " up" not in f,
    ),
    (
        "need",
        "verb",
        "You need to finish your homework before dinner.",
        "A1",
        lambda f: f == "... ____ to [verb]",
    ),
    (
        "rely",
        "verb",
        "We rely on renewable energy to power the town.",
        "B1",
        lambda f: f is not None and "____ on [someone/something]" in f,
    ),
    (
        "prevent",
        "verb",
        "Seatbelts prevent passengers from suffering serious injuries.",
        "B1",
        lambda f: f is not None and "from" in f,
    ),
    (
        "abandon",
        "verb",
        "They had to abandon the sinking ship before nightfall.",
        "B2",
        lambda f: f is None or "____" in f,
    ),
    # --- Nouns ---
    (
        "control",
        "noun",
        "The teacher had no control over the noisy class.",
        "A2",
        lambda f: f is not None and "[someone/something]" in f and ("over" in f or "of" in f),
    ),
    (
        "stranger",
        "noun",
        "She remained a stranger to the local residents.",
        "A2",
        lambda f: f == "... ____ to [someone]",
    ),
    (
        "voices",
        "noun",
        "We could hear voices coming from the next room.",
        "A1",
        lambda f: f == "... ____ died away",
    ),
    (
        "voice",
        "noun",
        "He spoke in a deep voice that calmed everyone down.",
        "A1",
        lambda f: f == "... to speak in a deep ____",
    ),
    (
        "freedom",
        "noun",
        "Citizens fought for the freedom to express their views.",
        "A2",
        lambda f: f is not None and ("to [verb]" in f or "of [something]" in f),
    ),
    (
        "chance",
        "noun",
        "Please give me a chance to explain what happened.",
        "A2",
        lambda f: f is not None and ("to [verb]" in f or "of [action in -ing form]" in f),
    ),
    (
        "stamp",
        "noun",
        "Do not forget to put a stamp on the envelope.",
        "A2",
        lambda f: f is not None and ("put a(n) ____" in f or "put a ____" in f),
    ),
    (
        "telephone",
        "noun",
        "We discussed the details over the telephone yesterday.",
        "A1",
        lambda f: f == "... the ____ rang",
    ),
    # --- Adjectives ---
    (
        "fond",
        "adj",
        "She is very fond of classical music and opera.",
        "B1",
        lambda f: f is not None and "____ of" in f,
    ),
    (
        "keen",
        "adj",
        "He is keen on learning new programming languages.",
        "B1",
        lambda f: f is not None and "on" in f,
    ),
    (
        "afraid",
        "adj",
        "The little boy was afraid of the dark room.",
        "A1",
        lambda f: f is not None and "____ of" in f,
    ),
    (
        "firm",
        "adj",
        "The manager gave a firm handshake to welcome the guest.",
        "B1",
        lambda f: f is None or "____" in f,
    ),
    (
        "aware",
        "adj",
        "Everyone must be aware of the safety rules.",
        "B1",
        lambda f: f == "... ____ of [something]",
    ),
    # --- Adverbs ---
    (
        "virtually",
        "adv",
        "It is virtually impossible to finish the work in one hour.",
        "B2",
        lambda f: f is None or "____" in f,
    ),
    (
        "closely",
        "adv",
        "The team examined the data closely before deciding.",
        "B1",
        lambda f: f is None or "____" in f,
    ),
    (
        "fortunately",
        "adv",
        "Fortunately, nobody was injured in the minor accident.",
        "B1",
        lambda f: f is None or "____" in f,
    ),
]


def test_oald_multi_pos_golden_slots_and_invariants(monkeypatch):
    _disable_llm(monkeypatch)
    nlp = LE.get_spacy()
    failures = []
    for word, pos, quote, cefr, check in GOLDEN_CASES:
        sk = LE._build_single_item_skeleton(
            {"word": word, "part_of_speech": pos, "quote": quote, "quoted_sentence": quote, "cefr": cefr},
            {word},
            {word},
            set(),
            nlp,
            has_multiple_candidates=False,
            passage_level=cefr,
        )
        if not sk:
            failures.append(f"{pos}:{word} -> DROPPED (None)")
            continue
        sf_raw = sk.get("cloze_slot_frame")
        sf_llm = (
            SlotFrame.from_symbolic_str(sf_raw).to_llm_surface(
                example_txt=sk.get("authentic_example") or "",
                skeleton=sk,
            )[0]
            if sf_raw
            else None
        )
        _assert_universal_frame_invariants(word, sf_llm)
        if not check(sf_llm):
            failures.append(f"{pos}:{word} -> unexpected frame={sf_llm!r} (pat={sk.get('best_pattern')!r})")

    assert not failures, "Golden slot mismatches:\n  " + "\n  ".join(failures)


def test_is_attested_phrase_slot_excludes_pattern_tier():
    assert LE.is_attested_phrase_slot("in ____", "ink") is False
    assert LE.is_attested_phrase_slot("in ____", "advance") is True
    assert LE.is_attested_phrase_slot("by ____", "accident") is True


def test_ink_not_tagged_set_phrase_and_eligible_for_proposer(monkeypatch):
    _disable_llm(monkeypatch)
    from librarian.linguistics_core.lexical_distractor_proposer import LexicalDistractorProposer

    item = {
        "word": "ink",
        "part_of_speech": "noun",
        "cefr_level": "B2",
        "definition": "coloured liquid for writing, drawing and printing",
        "quote": "No matter how hard I tried, it was impossible to fill this beautiful pen with ink and to this day it has never written a single world!",
        "example_usage": "He wrote very neatly in blue ink.",
        "collocations": ["in ink", "pen and ink"],
        "pattern": "in ink",
    }
    sks = LE.build_precomputed_target_skeletons([item], passage_level="B2")
    assert len(sks) == 1
    sk = sks[0]
    assert sk["part_of_speech"] == "noun"
    assert "pen and" not in (sk.get("cloze_slot_frame") or "").lower()
    assert "phrase_slot_peer" not in (sk.get("distractor_mechanisms") or {}).values()
    elig = LexicalDistractorProposer(LE)._collect_eligible(sks, "B2")
    assert len(elig) == 1 and elig[0]["target_word"] == "ink"


def test_plural_lemma_unification_extraction_and_quiz(monkeypatch):
    _disable_llm(monkeypatch)
    cands = LE.mine_vocabulary_skeletons(
        "Small boats loaded with wares carried diamonds, silks, and personal belongings.",
        target_count=10,
    )
    words = {c["word"] for c in cands}
    assert {"diamond", "silk", "ware", "belongings"}.issubset(words), words
    assert not (words & {"diamonds", "silks", "wares"}), words

    sks = LE.build_precomputed_target_skeletons(
        [
            {
                "word": "ware",
                "part_of_speech": "noun",
                "quote": "Small boats loaded with wares sped to the great liner as she was entering the harbour.",
                "definition": "things that somebody is selling, especially in the street or at a market",
            }
        ],
        target_count=1,
        passage_level="C1",
    )
    assert len(sks) == 1
    assert sks[0]["target_word"] == "wares"
    assert sks[0]["part_of_speech"] == "noun"
