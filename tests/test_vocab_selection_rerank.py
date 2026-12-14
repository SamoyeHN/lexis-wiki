"""Unit tests for syllabus-free LLM pedagogical vocabulary selection rerank."""

import json
from unittest.mock import MagicMock, patch

from librarian.evaluator import LogEvaluator
from librarian.linguistics import LinguisticEngine as LE


def _sample_cands():
    return [
        {"word": "everyday", "pos": "adj", "cefr": "B1", "quote": "Everyday life is busy."},
        {"word": "firm", "pos": "noun", "cefr": "B1", "quote": "The firm operates globally."},
        {"word": "attitude", "pos": "noun", "cefr": "B1", "quote": "A positive attitude helps."},
        {"word": "operate", "pos": "verb", "cefr": "B1", "quote": "Machines operate smoothly."},
        {"word": "happily", "pos": "adv", "cefr": "B1", "quote": "They lived happily."},
    ]


def test_vocab_selection_rerank_reorders_and_preserves_tail():
    cands = _sample_cands()
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {"selected": ["firm", "attitude", "operate"]}
        mock_llm_cls.return_value = mock_inst

        res = LE._rerank_vocab_candidates_via_llm(
            "Sample passage text.", cands, target_count=3, passage_cefr="B1", enable_llm_selection=True
        )
        assert [c["word"] for c in res[:3]] == ["firm", "attitude", "operate"]
        # Unpicked candidates must remain at the tail for Gate 2 backfill
        assert [c["word"] for c in res[3:]] == ["everyday", "happily"]


def test_vocab_selection_rerank_rejects_hallucinated_words():
    cands = _sample_cands()
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {"selected": ["unicorn_word", "attitude", "firm"]}
        mock_llm_cls.return_value = mock_inst

        res = LE._rerank_vocab_candidates_via_llm(
            "Sample passage text.", cands, target_count=3, passage_cefr="B1", enable_llm_selection=True
        )
        words = [c["word"] for c in res]
        assert "unicorn_word" not in words
        assert words[:2] == ["attitude", "firm"]


def test_vocab_selection_rerank_offline_fallback():
    cands = _sample_cands()
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.side_effect = RuntimeError("Connection refused")
        mock_llm_cls.return_value = mock_inst

        res = LE._rerank_vocab_candidates_via_llm(
            "Sample passage text.", cands, target_count=3, passage_cefr="B1", enable_llm_selection=True
        )
        assert [c["word"] for c in res] == [c["word"] for c in cands]


def test_syllabus_vocab_skips_llm_selection_rerank():
    text = "The firm operates globally and builds a positive attitude among staff."
    with patch.object(LE, "_rerank_vocab_candidates_via_llm") as mock_rerank:
        LE.extract_deterministic_vocabulary(
            text,
            syllabus_vocab=["firm", "attitude"],
            target_count=2,
            enable_llm_disambiguation=True,
        )
        assert mock_rerank.call_count == 0


def test_log_auditor_scores_vocab_selection_rerank_at_100():
    parsed = {"selected": ["firm", "attitude", "operate"]}
    res = LogEvaluator.evaluate_log({
        "log_name": "20261210_235500_vocab_selection_rerank.log",
        "task": "vocab_selection_rerank_JSON_MODE",
        "model": "gemma4:12b",
        "user_prompt": "CANDIDATES (5): ...",
        "raw_response": json.dumps(parsed),
        "parsed_json": parsed,
    })
    assert res["composite_score"] == 100.0
    assert res["flags"] == []


def test_vocab_selection_rerank_formats_pos_cefr_and_full_target_quote():
    long_sent = (
        "Except for one or two places such as Zermatt and Chamonix, which had rapidly become popular, "
        "Alpine villages tended to be impoverished settlements cut off from civilization."
    )
    cands = [
        {"word": "impoverished", "part_of_speech": "adjective", "quote": long_sent},
        {"word": "rapidly", "part_of_speech": "adverb", "quote": long_sent},
    ]
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {"selected": ["impoverished", "rapidly"]}
        mock_llm_cls.return_value = mock_inst
        LE._rerank_vocab_candidates_via_llm(
            long_sent, cands, target_count=1, passage_cefr="B1", enable_llm_selection=True
        )
        user_msg = mock_inst.chat.call_args[0][0][1]["content"]
        assert "1. impoverished (adjective" in user_msg, user_msg
        assert "tended to be impoverished settlements" in user_msg, user_msg
        assert '1. impoverished (adjective, C2) | "' not in user_msg, user_msg


def _ldoce_prep_fallback(orig_get):
    _preps = {
        "pending", "barring", "following", "amidst", "opposite",
        "through", "given", "regarding", "between", "despite",
    }
    _conjs = {"lest"}

    def _mock(word, *args, **kwargs):
        wl = str(word or "").strip().lower()
        if wl in _preps:
            return {"word": wl, "kind": "article", "pos": "preposition", "pos_all": ["preposition"]}
        if wl in _conjs:
            return {"word": wl, "kind": "article", "pos": "conjunction", "pos_all": ["conjunction"]}
        return orig_get(word, *args, **kwargs)

    return _mock


def test_participial_and_ldoce_preposition_recall_without_verb_hijack():
    prep_text = (
        "Sales of the drug have been stopped, pending further research. "
        "Barring a miracle, recovery remains unlikely. "
        "Given her interest in children, teaching seems ideal. "
        "She has said nothing regarding your request. "
        "Following the president's speech, questions began immediately. "
        "A light shines amidst the darkness."
    )
    verbal_text = "He was given a new job while she is following the map."
    if LE._is_ldoce_disabled():
        with patch.object(LE, "get_ldoce_entry", side_effect=_ldoce_prep_fallback(LE.get_ldoce_entry)):
            cands = LE.mine_vocabulary_skeletons(prep_text, target_count=30, passage_cefr="C1")
            verbal_cands = LE.mine_vocabulary_skeletons(verbal_text, target_count=30, passage_cefr="C1")
    else:
        cands = LE.mine_vocabulary_skeletons(prep_text, target_count=30, passage_cefr="C1")
        verbal_cands = LE.mine_vocabulary_skeletons(verbal_text, target_count=30, passage_cefr="C1")

    by_word = {c["word"]: c for c in cands}
    assert "pende" not in by_word
    for w in ("pending", "barring", "given", "regarding", "following", "amidst"):
        assert w in by_word, f"missing recalled preposition '{w}' in {list(by_word)}"
        assert by_word[w]["part_of_speech"] == "preposition", by_word[w]
        assert by_word[w].get("is_connective") is True, by_word[w]

    # True finite/passive verb uses must NOT be misclassified as prepositions
    verbal_by_word = {c["word"]: c for c in verbal_cands}
    assert "given" not in verbal_by_word
    assert "following" not in verbal_by_word


def test_cefr_tiered_function_word_gate_for_prepositions():
    text = (
        "The children walked through the tunnel opposite the park between two rivers in town on Monday. "
        "Despite the delay, sales have been stopped, pending further research. Barring unforeseen problems, work continued."
    )
    if LE._is_ldoce_disabled():
        with patch.object(LE, "get_ldoce_entry", side_effect=_ldoce_prep_fallback(LE.get_ldoce_entry)):
            a2_cands = LE.mine_vocabulary_skeletons(text, target_count=30, passage_cefr="A2")
            c1_cands = LE.mine_vocabulary_skeletons(text, target_count=30, passage_cefr="C1")
    else:
        a2_cands = LE.mine_vocabulary_skeletons(text, target_count=30, passage_cefr="A2")
        c1_cands = LE.mine_vocabulary_skeletons(text, target_count=30, passage_cefr="C1")

    a2_words = {c["word"]: c for c in a2_cands}
    for w in ("through", "opposite", "between"):
        assert w in a2_words, f"expected '{w}' in A2 recall pool: {list(a2_words)}"
        assert a2_words[w]["part_of_speech"] == "preposition"
    for structural in ("in", "on"):
        assert structural not in a2_words

    c1_words = {c["word"]: c for c in c1_cands}
    assert "through" not in c1_words
    assert "despite" not in c1_words
    assert "pending" in c1_words and c1_words["pending"]["part_of_speech"] == "preposition"
    assert "barring" in c1_words and c1_words["barring"]["part_of_speech"] == "preposition"


def test_vocab_selection_rerank_keeps_connectives_and_adapts_prompt_by_cefr():
    cands = [
        {"word": "given", "part_of_speech": "preposition", "cefr": "A2", "is_connective": True, "quote": "Given the risk, they paused."},
        {"word": "barring", "part_of_speech": "preposition", "cefr": "A2", "is_connective": True, "quote": "Barring delays, we open Friday."},
        {"word": "resilient", "part_of_speech": "adjective", "cefr": "C1", "quote": "Resilient teams adapt fast."},
        {"word": "mitigate", "part_of_speech": "verb", "cefr": "C1", "quote": "Measures mitigate risk."},
        {"word": "coherent", "part_of_speech": "adjective", "cefr": "C1", "quote": "A coherent strategy emerged."},
        {"word": "pragmatic", "part_of_speech": "adjective", "cefr": "C1", "quote": "They took a pragmatic approach."},
        {"word": "simple", "part_of_speech": "adjective", "cefr": "A1", "quote": "A simple plan worked."},
    ]
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {"selected": ["given", "resilient"]}
        mock_llm_cls.return_value = mock_inst

        res_c1 = LE._rerank_vocab_candidates_via_llm(
            "Sample C1 passage.", cands, target_count=1, passage_cefr="C1", enable_llm_selection=True
        )
        msgs_c1 = mock_inst.chat.call_args[0][0]
        sys_c1, user_c1 = msgs_c1[0]["content"], msgs_c1[1]["content"]
        assert "1. given (preposition, connective)" in user_c1, user_c1
        assert "2. barring (preposition, connective)" in user_c1, user_c1
        assert "given (preposition, A2)" not in user_c1, user_c1
        assert "simple" not in user_c1, user_c1
        assert "B2-C2" in sys_c1 and "participial prepositions" in sys_c1, sys_c1
        assert res_c1[0]["word"] == "given"

        LE._rerank_vocab_candidates_via_llm(
            "Sample A2 passage.", cands, target_count=1, passage_cefr="A2", enable_llm_selection=True
        )
        sys_a2 = mock_inst.chat.call_args[0][0][0]["content"]
        assert "B2-C2" not in sys_a2, sys_a2
        assert "CEFR A2" in sys_a2 and "spatial/temporal/logical prepositions" in sys_a2, sys_a2


def test_phrasal_particles_and_like_excluded_from_preposition_recall():
    text = (
        "The sudden storm cut off electricity across the valley while workers put down their tools "
        "to get out quickly. Old machines behave just like unreliable clocks, pending repair."
    )
    for lvl in ("A2", "B1", "C1"):
        if LE._is_ldoce_disabled():
            with patch.object(LE, "get_ldoce_entry", side_effect=_ldoce_prep_fallback(LE.get_ldoce_entry)):
                cands = LE.mine_vocabulary_skeletons(text, target_count=30, passage_cefr=lvl)
        else:
            cands = LE.mine_vocabulary_skeletons(text, target_count=30, passage_cefr=lvl)
        words = {c["word"] for c in cands}
        for bad in ("off", "down", "out", "like"):
            assert bad not in words, f"'{bad}' leaked at level {lvl}: {words}"


def test_preposition_skeletons_survive_gate3_and_route_unindexed_to_proposer():
    from librarian.linguistics_core.lexical_distractor_proposer import LexicalDistractorProposer

    items = [
        {
            "word": "notwithstanding",
            "part_of_speech": "preposition",
            "definition": "[formal] in spite of something",
            "quote": "Notwithstanding recent fiscal turbulence, regional regulators approved the merger.",
        },
        {
            "word": "alongside",
            "part_of_speech": "preposition",
            "definition": "next to or at the side of something",
            "quote": "Regulators approved the merger alongside strict transparency safeguards.",
        },
        {
            "word": "given",
            "part_of_speech": "preposition",
            "definition": "taking something into account",
            "quote": "Given the accelerating pace of modernization, policymakers issued new guidelines.",
        },
        {
            "word": "pending",
            "part_of_speech": "preposition",
            "definition": "[formal] while waiting for something, or until something happens",
            "quote": "Deployment has been suspended, pending independent safety verification.",
        },
        {
            "word": "barring",
            "part_of_speech": "preposition",
            "definition": "unless something happens",
            "quote": "Barring an unforeseen supply shock, output will stabilize by autumn.",
        },
    ]
    skels = LE.build_precomputed_target_skeletons(items, target_count=5, passage_level="C1")
    built_words = {s["target_word"] for s in skels}
    assert built_words == {"notwithstanding", "alongside", "given", "pending", "barring"}, skels

    # Indexed function words use paradigm mechanisms (never random corpus nouns like 'cucumber')
    for sk in skels:
        opts_l = {o.lower() for o in sk["prescribed_options"]}
        assert not (opts_l & {"cucumber", "democracy", "sword", "sealed"}), sk
        mechs = sk.get("distractor_mechanisms") or {}
        assert any(str(v).startswith("function_word_") for v in mechs.values()), (sk["target_word"], mechs)

    # Proposer accepts unindexed part_of_speech='function_word' skeletons while skipping indexed ones
    proposer = LexicalDistractorProposer(LE)
    captured_words = []

    def _fake_llm(eligible):
        captured_words.extend(e["target_word"] for e in eligible)
        return {
            "items": [
                {
                    "id": e["id"],
                    "siblings": [
                        {"word": "despite", "distinction": "concession"},
                        {"word": "following", "distinction": "sequence"},
                        {"word": "concerning", "distinction": "topic"},
                        {"word": "throughout", "distinction": "duration"},
                    ]
                    if e["target_word"] == "pending"
                    else [
                        {"word": "given", "distinction": "assuming"},
                        {"word": "despite", "distinction": "concession"},
                        {"word": "including", "distinction": "inclusion"},
                        {"word": "without", "distinction": "absence"},
                    ],
                }
                for e in eligible
            ]
        }

    with patch.object(proposer, "_call_llm", side_effect=_fake_llm):
        updated = proposer.propose_for_skeletons(skels, passage_level="C1", enabled=True)

    assert set(captured_words) == {"pending", "barring"}, captured_words
    assert updated == 2
    by_target = {s["target_word"]: s for s in skels}
    assert "llm_func_taxonomy" in (by_target["pending"].get("distractor_mechanisms") or {}).values()
    assert "llm_func_taxonomy" in (by_target["barring"].get("distractor_mechanisms") or {}).values()


def test_conjunction_recall_pos_and_proposer_routing():
    from librarian.linguistics_core.lexical_distractor_proposer import LexicalDistractorProposer

    text = (
        "Northern factories adopted robotics, whereas southern plants retained manual assembly. "
        "Regulators approved the merger, albeit on a smaller scale than expected. "
        "Autonomous shuttles may run overnight, provided engineers certify the firmware. "
        "Clinics will remain solvent, assuming subsidies arrive before winter. "
        "Workers reinforced the coastal levee lest storm surges inundate nearby homes."
    )
    if LE._is_ldoce_disabled():
        with patch.object(LE, "get_ldoce_entry", side_effect=_ldoce_prep_fallback(LE.get_ldoce_entry)):
            cands = LE.mine_vocabulary_skeletons(text, target_count=50, passage_cefr="C1")
    else:
        cands = LE.mine_vocabulary_skeletons(text, target_count=50, passage_cefr="C1")

    by_word = {c["word"]: c for c in cands}
    for w in ("whereas", "albeit", "provided", "assuming", "lest"):
        assert w in by_word, f"missing conjunction '{w}' in {list(by_word)}"
        assert by_word[w]["part_of_speech"] == "conjunction", by_word[w]
        assert by_word[w].get("is_connective") is True, by_word[w]

    items = [
        {
            "word": "whereas",
            "part_of_speech": "conjunction",
            "definition": "used to compare two facts and show a contrast",
            "quote": "Northern factories adopted robotics, whereas southern plants retained manual assembly.",
        },
        {
            "word": "albeit",
            "part_of_speech": "conjunction",
            "definition": "used to add information that reduces the force of what you just said",
            "quote": "Regulators approved the merger, albeit on a smaller scale than expected.",
        },
        {
            "word": "provided",
            "part_of_speech": "conjunction",
            "definition": "only if a particular thing happens or is true",
            "quote": "Autonomous shuttles may run overnight, provided engineers certify the firmware.",
        },
        {
            "word": "lest",
            "part_of_speech": "conjunction",
            "definition": "in order to make sure that something will not happen",
            "quote": "Workers reinforced the coastal levee lest storm surges inundate nearby homes.",
        },
    ]
    skels = LE.build_precomputed_target_skeletons(items, target_count=4, passage_level="C1")
    assert {s["target_word"] for s in skels} == {"whereas", "albeit", "provided", "lest"}, skels

    proposer = LexicalDistractorProposer(LE)
    captured = []

    def _fake_llm(eligible):
        captured.extend((e["target_word"], e["pos"]) for e in eligible)
        return {
            "items": [
                {
                    "id": e["id"],
                    "siblings": [
                        {"word": "unless", "distinction": "negative condition"},
                        {"word": "although", "distinction": "concession"},
                        {"word": "whereas", "distinction": "contrast"},
                        {"word": "provided", "distinction": "positive condition"},
                    ],
                }
                for e in eligible
            ]
        }

    with patch.object(proposer, "_call_llm", side_effect=_fake_llm):
        updated = proposer.propose_for_skeletons(skels, passage_level="C1", enabled=True)

    assert len(captured) == 1 and captured[0][0] == "lest", captured
    if not LE._is_ldoce_disabled():
        assert captured[0][1] == "conj", captured
    else:
        assert captured[0][1] in ("prep", "conj"), captured
    assert updated == 1
    lest_sk = next(s for s in skels if s["target_word"] == "lest")
    assert "llm_func_taxonomy" in (lest_sk.get("distractor_mechanisms") or {}).values()

    ass_dists, _ = LE.get_function_word_distractors("assuming", target_count=3)
    assert "if" not in ass_dists and "provided" not in ass_dists, ass_dists
