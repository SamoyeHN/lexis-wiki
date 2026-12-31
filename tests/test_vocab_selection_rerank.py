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
        assert "PASSAGE:" in user_msg, user_msg
        assert "WORD CANDIDATES" not in user_msg, user_msg
        assert "tended to be impoverished settlements" in user_msg, user_msg


def _ldoce_prep_fallback(orig_get):
    _preps = {
        "pending", "barring", "following", "amidst", "opposite",
        "through", "given", "regarding", "between", "despite",
    }
    _conjs = {"lest", "albeit"}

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
        assert "WORD CANDIDATES" not in user_c1, user_c1
        assert "B2-C2" not in sys_c1, sys_c1
        assert "CEFR C1" in sys_c1, sys_c1
        assert res_c1[0]["word"] == "given"

        LE._rerank_vocab_candidates_via_llm(
            "Sample A2 passage.", cands, target_count=1, passage_cefr="A2", enable_llm_selection=True
        )
        sys_a2 = mock_inst.chat.call_args[0][0][0]["content"]
        assert "WORD CANDIDATES" not in mock_inst.chat.call_args[0][0][1]["content"]
        assert "CEFR A2" in sys_a2, sys_a2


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

    def _fake_llm(eligible, **_kwargs):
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

    def _fake_llm(eligible, **_kwargs):
        captured.extend((e["target_word"], e["pos"]) for e in eligible)
        return {
            "items": [
                {
                    "id": e["id"],
                    "siblings": (
                        [
                            {"word": "unless", "distinction": "condition"},
                            {"word": "because", "distinction": "cause"},
                            {"word": "until", "distinction": "time"},
                            {"word": "since", "distinction": "time/cause"},
                        ]
                        if e["target_word"] == "lest"
                        else [
                            {"word": "although", "distinction": "full-clause concession"},
                            {"word": "whereas", "distinction": "contrastive clause"},
                            {"word": "provided", "distinction": "condition"},
                            {"word": "assuming", "distinction": "condition"},
                        ]
                    ),
                }
                for e in eligible
            ]
        }

    with patch.object(proposer, "_call_llm", side_effect=_fake_llm):
        updated = proposer.propose_for_skeletons(skels, passage_level="C1", enabled=True)

    assert {w for w, _ in captured} == {"albeit", "lest"}, captured
    if not LE._is_ldoce_disabled():
        assert all(p == "conj" for _, p in captured), captured
    else:
        assert all(p in ("prep", "conj") for _, p in captured), captured
    assert updated == 2
    by_tgt = {s["target_word"]: s for s in skels}
    assert "llm_func_taxonomy" in (by_tgt["lest"].get("distractor_mechanisms") or {}).values()
    assert "llm_func_taxonomy" in (by_tgt["albeit"].get("distractor_mechanisms") or {}).values()

    ass_dists, _ = LE.get_function_word_distractors("assuming", target_count=3)
    assert "if" not in ass_dists and "provided" not in ass_dists, ass_dists

    elig = proposer._collect_eligible(
        [
            {
                "target_word": "albeit",
                "base_headword": "albeit",
                "part_of_speech": "function_word",
                "definition": "used to reduce force",
                "authentic_example": "He accepted the job, albeit with some hesitation.",
                "cloze_slot_frame": "... ____ [adjective/phrase]",
            }
        ],
        "C1",
    )
    assert elig and "no conjunctive adverbs" in elig[0]["allowed_distractor_cefr"].lower(), elig


def test_purpose_manner_paradigms_and_conjunction_direct_notes():
    st_dists, st_meta = LE.get_function_word_distractors("so that", target_count=3)
    assert len(st_dists) == 3 and "in order that" not in st_dists, st_dists
    assert st_meta["paradigm_family"] == "purpose"
    assert "in order to" in st_dists

    ic_dists, ic_meta = LE.get_function_word_distractors("in case", target_count=3)
    assert len(ic_dists) == 3 and ic_meta["paradigm_family"] == "purpose", ic_dists

    ai_dists, ai_meta = LE.get_function_word_distractors("as if", target_count=3)
    assert len(ai_dists) == 3 and "as though" not in ai_dists, ai_dists
    assert ai_meta["paradigm_family"] == "manner" and "like" in ai_dists

    wh_dists, wh_meta = LE.get_function_word_distractors("whether", target_count=3)
    assert wh_meta["paradigm_family"] == "noun_clause" and "if" in wh_dists, wh_dists
    assert LE.get_function_word_distractors("if", target_count=3)[1]["paradigm_family"] == "condition"

    skels = LE.build_precomputed_target_skeletons(
        [
            {
                "word": "whether",
                "part_of_speech": "conjunction",
                "definition": "used when talking about a choice or doubt between two possibilities",
                "quote": "Auditors still question whether municipal reserves can cover liabilities.",
            },
            {
                "word": "albeit",
                "part_of_speech": "conjunction",
                "definition": "used to add information that reduces the force of what you just said",
                "quote": "Regulators approved the merger, albeit on a much smaller scale.",
            },
            {
                "word": "lest",
                "part_of_speech": "conjunction",
                "definition": "in order to make sure that something will not happen",
                "quote": "Workers reinforced the levee lest storm surges inundate nearby homes.",
            },
            {
                "word": "although",
                "part_of_speech": "conjunction",
                "definition": "used to introduce a statement that makes the main statement seem surprising",
                "quote": "Although early prototypes struggled, recent models perform well.",
            },
        ],
        target_count=4,
        passage_level="C1",
    )
    by_w = {s["target_word"]: s for s in skels}
    assert set(by_w) == {"whether", "albeit", "lest", "although"}, by_w
    assert by_w["albeit"]["cloze_slot_frame"] == "... ____ [adjective/phrase]"
    assert by_w["lest"]["cloze_slot_frame"] == "... ____ [clause]"
    assert "whether-only position" in by_w["whether"]["micro_task"]
    assert "concise adjective, adverb, or prepositional phrase" in by_w["albeit"]["micro_task"]
    assert "should + verb" in by_w["lest"]["micro_task"]
    assert "Never pair '____' with 'but'" in by_w["although"]["micro_task"]

    # Multi-word conjunctions ('so that', 'in case', 'as if') must route as function_word (never phrase/half-slice)
    mw_skels = LE.build_precomputed_target_skeletons(
        [
            {
                "word": "so that",
                "part_of_speech": "conjunction",
                "definition": "in order to make something happen",
                "quote": "I left early so that I would not miss the train.",
            },
            {
                "word": "in case",
                "part_of_speech": "conjunction",
                "definition": "as a way of being safe from something that might happen",
                "quote": "Take an umbrella in case it rains.",
            },
            {
                "word": "as if",
                "part_of_speech": "conjunction",
                "definition": "in a way that makes it seem to be true",
                "quote": "He talked as if he knew everything about the project.",
            },
        ],
        target_count=3,
        passage_level="C1",
    )
    mw_by_w = {s["target_word"]: s for s in mw_skels}
    assert set(mw_by_w) == {"so that", "in case", "as if"}, mw_by_w
    for mw_k in ("so that", "in case", "as if"):
        sk = mw_by_w[mw_k]
        assert sk["part_of_speech"] == "function_word", sk
        assert sk["cloze_slot_frame"] == "... ____ [clause]", sk
        mechs = sk.get("distractor_mechanisms") or {}
        assert any(str(v).startswith("function_word_") for v in mechs.values()), (mw_k, mechs)
        opts_l = {o.lower() for o in sk["prescribed_options"]}
        assert not (opts_l & {"concern with", "predicament", "damned"}), (mw_k, opts_l)


def test_multi_family_function_word_selects_family_by_definition():
    w_time, meta_wt = LE.get_function_word_distractors(
        "while",
        definition="during the time that something is happening",
    )
    w_conc, meta_wc = LE.get_function_word_distractors(
        "while",
        definition="used to contrast two things; although; whereas",
    )
    assert meta_wt["paradigm_family"] == "time", (w_time, meta_wt)
    assert meta_wc["paradigm_family"] == "concession", (w_conc, meta_wc)

    s_time, meta_st = LE.get_function_word_distractors(
        "since",
        definition="from a particular time in the past until now",
    )
    s_cause, meta_sc = LE.get_function_word_distractors(
        "since",
        definition="because of something or for the reason that",
    )
    assert meta_st["paradigm_family"] == "time", (s_time, meta_st)
    assert meta_sc["paradigm_family"] == "cause", (s_cause, meta_sc)

    t_scope, meta_ts = LE.get_function_word_distractors(
        "throughout",
        definition="in every part of a place, area, or country",
    )
    t_time, meta_tt = LE.get_function_word_distractors(
        "throughout",
        definition="during the whole period of time of an event or year",
    )
    assert meta_ts["paradigm_family"] == "scope", (t_scope, meta_ts)
    assert meta_tt["paradigm_family"] == "time", (t_time, meta_tt)

    b_adv, meta_ba = LE.get_function_word_distractors(
        "besides",
        definition="used when adding another point to support an argument",
        quote="I don't want to go; besides, it is much too late.",
    )
    assert meta_ba["syntactic_type"] == "adverbial", (b_adv, meta_ba)


def test_cefr_rescue_for_passage_and_b1_i_plus_one_guidance():
    # 1. _calibrated_word_cefr_float rescues cefrpy false-A1/A2 words when PedLex/OALD rank is C1/C2
    assert LE._calibrated_word_cefr_float("disillusionment", 6.0) >= 5.0
    assert LE._calibrated_word_cefr_float("resent", 5.0) >= 5.0
    assert LE._calibrated_word_cefr_float("happy", 1.0) <= 2.0

    # 2. B1 vocab selection rerank prompt uses i+1 B1-B2 + AWL guidance (not rigid B1-only lock)
    cands = [
        {"word": "attitude", "pos": "noun", "cefr": "B1", "quote": "A positive attitude helps."},
        {"word": "inevitable", "pos": "adj", "cefr": "B2", "quote": "Change is inevitable."},
        {"word": "disillusionment", "pos": "noun", "cefr": "C2", "quote": "Disillusionment set in."},
        {"word": "forgive", "pos": "verb", "cefr": "B1", "quote": "Learn to forgive."},
    ]
    captured_sys = []

    class _FakeClient:
        def chat(self, messages, **_kwargs):
            captured_sys.append(messages[0]["content"])
            return {"selected": ["inevitable", "disillusionment", "attitude"]}

    with patch("librarian.llm.LLMClient", return_value=_FakeClient()):
        LE._rerank_vocab_candidates_via_llm(
            "Sample B1 passage text.",
            cands,
            target_count=3,
            passage_cefr="B1",
            enable_llm_selection=True,
        )
    assert len(captured_sys) == 1
    assert "pedagogical" in captured_sys[0] and "testable" in captured_sys[0] and "domain" in captured_sys[0], captured_sys[0]
    assert "CEFR B1" in captured_sys[0], captured_sys[0]

    if LE._is_ldoce_disabled() or not LE._ensure_ldoce_conn():
        return

    # 3. _fast_cefr_lemma_and_score rescues C1/C2 words mis-scored as A1/A2 by cefrpy
    analyzer = LE.get_cefr_analyzer()
    for w in ("disillusionment", "infallibility", "unreasoning", "secretive", "resent"):
        _lem, sc = LE._fast_cefr_lemma_and_score(w, analyzer)
        assert sc is not None and sc >= 5.0, (w, _lem, sc)
    # Under pure-PedLex OALD 10 CEFR (no cefrpy), 'cowed' is accurately rated C1/C2 rather than A1/A2 'cow'
    _cow_lem, cow_sc = LE._fast_cefr_lemma_and_score("cowed", analyzer)
    assert cow_sc is not None and cow_sc >= 5.0, (_cow_lem, cow_sc)

    # 4. Adolescence passage evaluates to B2 (not crushed to B1 by cefrpy false A1/A2 scores)
    adolescence_passage = (
        "Parents are often upset when their children praise the homes of their friends and regard it as a slur on "
        "their own cooking, or cleaning, or furniture, and often are foolish enough to let the adolescents see "
        "that they are annoyed. They may even accuse them of disloyalty, or make some spiteful remark about the "
        "friends' parents. Such a loss of dignity and descent into childish behaviour on the part of the adults "
        "deeply shocks the adolescents, and makes them resolve that in future they will not talk to their parents "
        "about the places or people they visit.\n\n"
        "Disillusionment with the parents, however good and adequate they may be both as parents and as "
        "individuals, is to some degree inevitable. Most children have such a high ideal of their parents, unless "
        "the parents themselves have been unsatisfactory, that it can hardly hope to stand up to a realistic "
        "evaluation. Parents would be greatly surprised and deeply touched if they realized how much belief their "
        "children usually have in their character and infallibility, and how much this faith means to a child. "
        "If parents were prepared for this adolescent reaction, and realized that it was a sign that the child "
        "was growing up and developing valuable powers of observation and independent judgment, they would not "
        "be so hurt, and therefore would not drive the child into opposition by resenting and resisting it. "
        "The adolescent, with his passion for sincerity, always respects a parent who admits that he is wrong, "
        "or ignorant, or even that he has been unfair or unjust. What the child cannot forgive is the parent's "
        "refusal to admit these charges if the child knows them to be true.\n\n"
        "Victorian parents believed that they kept their dignity by retreating behind an unreasoning authoritarian "
        "attitude; in fact they did nothing of the kind, but children were then too cowed to let them know how "
        "they really felt. Today we tend to go to the other extreme, but on the whole this is a healthier attitude "
        "both for the child and the parent. It is always wiser and safer to face up to reality, however painful "
        "it may be at the moment."
    )
    # 4. Adolescence passage evaluates to B2/C1 (not crushed to B1; pure-PedLex OALD 10 rates it C1 with 15.9% C1+ lexis & syn=0.21)
    assert LE.calculate_text_cefr(adolescence_passage) in ("B2", "C1")


def test_two_bucket_rerank_splits_core_testable_and_domain_glossary():
    cands = _sample_cands()
    passage = (
        "The firm operates globally and builds a positive attitude. "
        "Galileo faced the Inquisition with his spyglass."
    )
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {
            "core_testable": [
                {"item": "firm", "headword": "firm"},
                {"item": "attitude", "headword": "attitude"},
            ],
            "domain_glossary": [
                {"term": "Inquisition", "gloss": "A judicial institution of the Catholic Church."}
            ],
        }
        mock_llm_cls.return_value = mock_inst

        res = LE._rerank_vocab_candidates_via_llm(
            passage, cands, target_count=3, passage_cefr="C1", enable_llm_selection=True
        )
        core = [c for c in res if c.get("quiz_tier") != "domain_glossary"]
        dom = [c for c in res if c.get("quiz_tier") == "domain_glossary"]
        assert [c["word"] for c in core[:2]] == ["firm", "attitude"]
        assert len(dom) == 1 and dom[0]["word"] == "Inquisition"
        assert "Catholic Church" in dom[0]["gloss_fallback"]

    # Quiz skeleton builder must prioritize core_testable over domain_glossary
    sk_input = [
        {"word": "Inquisition", "part_of_speech": "domain term", "definition": "A judicial institution.", "quiz_tier": "domain_glossary"},
        {"word": "firm", "part_of_speech": "noun", "definition": "a business company", "quiz_tier": "core_testable"},
    ]
    sks = LE.build_precomputed_target_skeletons(sk_input, target_count=1, enable_llm_rerank=False)
    assert len(sks) == 1
    assert sks[0]["target_word"] == "firm"


def test_four_channel_idiom_and_word_pattern_resolution():
    cands = [
        {"word": "disposal", "part_of_speech": "noun", "quote": "The ship was put at the disposal of the Royal Society."},
        {"word": "associate", "part_of_speech": "adjective", "quote": "A burst of activity associated with submarine cables."},
        {"word": "observation", "part_of_speech": "noun", "quote": "Confirmed the observation."},
    ]
    passage = (
        "The ship was put at the disposal of the Royal Society. "
        "A burst of activity associated with submarine cables confirmed the observation."
    )
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {
            "core_testable": [
                {"item": "put at the disposal of", "headword": "disposal", "channel": "idiom", "dict_pattern": "at somebody's disposal"},
                {"item": "associated with", "headword": "associate", "channel": "word_pattern", "dict_pattern": "associate somebody/something with somebody/something"},
                {"item": "a passing thought", "headword": "thought", "channel": "free_collocation", "dict_pattern": ""},
            ],
            "domain_glossary": [],
        }
        mock_llm_cls.return_value = mock_inst

        res = LE._rerank_vocab_candidates_via_llm(
            passage, cands, target_count=2, passage_cefr="C1", enable_llm_selection=True
        )
        words = [c["word"] for c in res]
        assert any("disposal" in w and c.get("part_of_speech") == "idiom" for w, c in zip(words, res))
        assert "thought" not in words
        assert "associate" in words


def test_canonicalize_strips_trailing_bare_object_placeholder():
    cands = [
        {"word": "means", "part_of_speech": "noun", "quote": "He achieved this by means of careful study."},
        {"word": "study", "part_of_speech": "noun", "quote": "He achieved this by means of careful study."},
    ]
    passage = "He achieved this by means of careful study."
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {
            "core_testable": [
                {"item": "by means of something", "headword": "means", "channel": "idiom", "dict_pattern": "by means of something"},
            ],
            "domain_glossary": [],
        }
        mock_llm_cls.return_value = mock_inst

        res = LE._rerank_vocab_candidates_via_llm(
            passage, cands, target_count=1, passage_cefr="C1", enable_llm_selection=True
        )
        words = [c["word"].lower() for c in res]
        assert "by means of" in words
        assert "by means of something" not in words


def test_markdown_renderer_sections_domain_glossary_and_roundtrips():
    from librarian.processor import WikiProcessor
    from librarian.schemas import VocabularyExtraction, VocabularyItem

    proc = WikiProcessor()
    ext = VocabularyExtraction(
        title="Test Unit Vocabulary",
        vocabulary=[
            VocabularyItem(
                word="Inquisition",
                part_of_speech="noun",
                definition="a judicial institution of the Catholic Church",
                quoted_sentence="Galileo faced the Inquisition.",
                example_usage="He was questioned by the Inquisition.",
                quiz_tier="domain_glossary",
            ),
            VocabularyItem(
                word="confine",
                part_of_speech="verb",
                definition="to keep inside limits",
                quoted_sentence="Knowledge was confined to the surface.",
                example_usage="The work will not be confined to Glasgow.",
                quiz_tier="core_testable",
            ),
        ],
    )
    md = proc._format_as_markdown(ext, "vocabulary", "Test_Unit.md")
    assert "# Domain & Background Glossary" in md
    assert md.index("[[confine]]") < md.index("# Domain & Background Glossary") < md.index("[[Inquisition]]")
    assert "core_testable" not in md
    assert "domain_glossary" in md

    parsed = LE._normalize_vocab_items_input(md, preserve_slash_slots=True)
    by_w = {p["word"].lower(): p for p in parsed}
    assert by_w["confine"]["quiz_tier"] == "core_testable"
    assert by_w["inquisition"]["quiz_tier"] == "domain_glossary"


def test_syllabus_free_canonicalizes_inflected_alias_dedupes_pv_head_and_normalizes_your():
    cands = [
        {"word": "manipulate", "part_of_speech": "verb", "quote": "They manipulated the figures."},
        {"word": "refer", "part_of_speech": "verb", "quote": "The rules refer to students."},
        {"word": "budget", "part_of_speech": "noun", "quote": "The budget was tight."},
    ]
    passage = (
        "They manipulated the figures. "
        "The rules refer to students. "
        "Never close your mind to new ideas. "
        "The budget was tight."
    )
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {
            "core_testable": [
                {"item": "manipulated", "headword": "manipulate", "channel": "word", "dict_pattern": ""},
                {"item": "refer to", "headword": "refer", "channel": "word", "dict_pattern": "refer to somebody/something"},
                {"item": "close your mind to", "headword": "mind", "channel": "idiom", "dict_pattern": "close your mind to something"},
            ],
            "domain_glossary": [],
        }
        mock_llm_cls.return_value = mock_inst

        res = LE._rerank_vocab_candidates_via_llm(
            passage, cands, target_count=2, passage_cefr="B2", enable_llm_selection=True
        )
        words = [c["word"].lower() for c in res]
        assert "manipulate" in words
        assert "manipulated" not in words
        assert "refer to" in words
        assert "refer" not in words
        assert any("one's" in w and "mind" in w for w in words), words


def test_extract_deterministic_vocabulary_emits_locked_sense_idx():
    text = "The firm operates globally and builds a positive attitude among staff."
    items = LE.extract_deterministic_vocabulary(
        text,
        syllabus_vocab=["firm", "attitude"],
        target_count=2,
        enable_llm_disambiguation=False,
    )
    assert items
    for it in items:
        assert "sense_idx" in it
        assert isinstance(it["sense_idx"], int)
        assert it["sense_idx"] >= 0


def test_get_vocab_card_enrichment_honors_explicit_sense_idx_without_relock():
    with patch.object(LE, "_lock_sense", side_effect=AssertionError("_lock_sense must not be called")):
        enr = LE.get_vocab_card_enrichment(
            "associate",
            pos="verb",
            definition="to make a connection between people or things in your mind",
            sense_idx=0,
        )
    assert isinstance(enr, dict)


def test_syllabus_and_markdown_trusts_locked_pos_and_sense_idx_without_resolve():
    from librarian.processor import SyllabusAndMarkdownMixin as _SMM
    from librarian.config import config

    class _DummyProc(_SMM):
        def __init__(self):
            self.config = config

    data = {
        "title": "Test Unit",
        "vocabulary": [
            {
                "word": "associate",
                "part_of_speech": "verb",
                "sense_idx": 0,
                "definition": "to make a connection between people or things in your mind",
                "quoted_sentence": "A burst of activity associated with submarine cables.",
                "example_usage": "I always associate the smell of baking with my childhood.",
                "quiz_tier": "core_testable",
            }
        ],
    }
    proc = _DummyProc()
    with patch.object(LE, "resolve_item_pos", side_effect=AssertionError("resolve_item_pos must not be called")):
        md = proc._format_as_markdown(data, "vocabulary", "Test_Unit.md")
    assert "## [[associate]] verb" in md
    assert "sense_idx" not in md


def test_over_budget_syllabus_vocab_routes_through_two_bucket_rerank():
    text = (
        "The university encourages students to pursue new ideas, "
        "build strong foundations, and explore fascinating resources."
    )
    syl = ["pursue", "foundation", "explore", "resource"]
    with patch.object(LE, "_rerank_vocab_candidates_via_llm", wraps=LE._rerank_vocab_candidates_via_llm) as mock_rerank:
        LE.extract_deterministic_vocabulary(
            text,
            syllabus_vocab=syl,
            syllabus_expressions=["pursue new ideas"],
            target_count=2,
            enable_llm_disambiguation=True,
        )
        assert mock_rerank.call_count == 1
        args, kwargs = mock_rerank.call_args
        assert kwargs.get("syllabus_priority") is True
        assert kwargs.get("syllabus_expressions") == ["pursue new ideas"]

    cands = [
        {"word": w, "is_syllabus": True, "quote": text, "sid": "S-1"}
        for w in syl
    ]
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {
            "core_testable": [
                {"item": "pursue", "headword": "pursue", "channel": "word", "dict_pattern": ""},
                {"item": "explore", "headword": "explore", "channel": "word", "dict_pattern": ""},
            ],
            "domain_glossary": [
                {"term": "foundation", "gloss": "an underlying basis"},
            ],
        }
        mock_llm_cls.return_value = mock_inst
        LE._rerank_vocab_candidates_via_llm(
            text,
            cands,
            target_count=2,
            passage_cefr="B2",
            enable_llm_selection=True,
            syllabus_priority=True,
            syllabus_expressions=["pursue new ideas"],
        )
        user_prompt = mock_inst.chat.call_args[0][0][1]["content"]
        assert "SYLLABUS WORDS:" in user_prompt
        assert "SYLLABUS EXPRESSIONS:" in user_prompt


def test_canonicalize_strips_oald_ellipsis_from_phrase_headwords():
    passage = "In all probability, the outdoor festival will be postponed due to snow."
    cands = [
        {"word": "festival", "part_of_speech": "noun", "quote": passage},
        {"word": "postpone", "part_of_speech": "verb", "quote": passage},
    ]
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {
            "core_testable": [
                {
                    "item": "in all probability",
                    "headword": "probability",
                    "channel": "idiom",
                    "dict_pattern": "in all probability…",
                }
            ],
            "domain_glossary": [],
        }
        mock_llm_cls.return_value = mock_inst
        res = LE._rerank_vocab_candidates_via_llm(
            passage, cands, target_count=1, passage_cefr="B2", enable_llm_selection=True
        )
    words = [c["word"] for c in res]
    assert "in all probability" in words, words
    assert all("…" not in w and "..." not in w for w in words), words

    md = (
        "## [[in all probability…]] set phrase B1\n"
        "- **Definition**: very likely\n"
        f"- **Quoted Sentence**: {passage}\n"
        "- **Example Usage**: In all probability, she will win.\n"
    )
    parsed = LE._normalize_vocab_items_input(md, preserve_slash_slots=True)
    assert parsed and parsed[0]["word"] == "in all probability"
    assert "…" not in parsed[0]["word"]


def test_rerank_includes_numbered_sentences_and_phrase_candidates_and_resolves_sid_pos():
    passage = (
        "The cannon ports were closed tightly during the storm. "
        "The ship began listing to port as the waves rose. "
        "The lower gun-ports were below water and the inrush sealed the ship's fate."
    )
    cands = [
        {"word": "port", "part_of_speech": "verb", "quote": "The cannon ports were closed tightly during the storm."},
        {"word": "seal", "part_of_speech": "verb", "quote": "The lower gun-ports were below water and the inrush sealed the ship's fate."},
    ]
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {
            "core_testable": [
                {
                    "item": "port",
                    "headword": "port",
                    "channel": "word",
                    "sid": "S2",
                    "pos": "noun",
                },
                {
                    "item": "seal the ship's fate",
                    "headword": "seal",
                    "channel": "free_collocation",
                    "dict_pattern": "seal somebody's/something's fate",
                    "sid": "S99",  # invalid/hallucinated -> falls back to _locate_quote_for_term
                    "pos": "nonexistent_pos",  # unsupported -> ignored
                },
            ],
            "domain_glossary": [],
        }
        mock_llm_cls.return_value = mock_inst
        res = LE._rerank_vocab_candidates_via_llm(
            passage, cands, target_count=1, passage_cefr="C1", enable_llm_selection=True
        )
        user_prompt = mock_inst.chat.call_args[0][0][1]["content"]

    assert "[S-1]" in user_prompt and "[S-2]" in user_prompt
    assert "WORD CANDIDATES" not in user_prompt

    by_w = {c["word"]: c for c in res}
    # 1. Valid sid S2 normalizes to S-2, overrides default first-occurrence S-1, and validated LLM pos fixes mistagged 'verb' -> 'noun'
    assert by_w["port"]["sid"] == "S-2"
    assert "listing to port" in by_w["port"]["quote"]
    assert by_w["port"]["part_of_speech"] == "noun"

    # 2. free_collocation with valid headword + dict_pattern is NOT dropped; attaches hint_pattern to 'seal'
    assert "seal" in by_w, res
    assert by_w["seal"]["hint_pattern"] == "seal somebody's/something's fate"
    assert by_w["seal"]["part_of_speech"] == "verb"
    assert "sealed the ship's fate" in by_w["seal"]["quote"]


def test_rerank_emits_phrase_and_pattern_candidates_section():
    passage = (
        "For nearly three centuries she lay at the bottom of the harbour. "
        "We must dispose of the old equipment safely."
    )
    cands = [
        {"word": "harbour", "part_of_speech": "noun", "quote": passage},
        {"word": "equipment", "part_of_speech": "noun", "quote": passage},
    ]
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {"core_testable": [], "domain_glossary": []}
        mock_llm_cls.return_value = mock_inst
        LE._rerank_vocab_candidates_via_llm(
            passage, cands, target_count=1, passage_cefr="B2", enable_llm_selection=True
        )
        user_prompt = mock_inst.chat.call_args[0][0][1]["content"]

    assert "PHRASE & PATTERN CANDIDATES" not in user_prompt
    assert "PASSAGE:" in user_prompt


def test_domain_glossary_canonicalizes_plural_nouns_to_dictionary_headword():
    passage = (
        "These intimations of a something behind and beyond are not evil humour, "
        "or whimsies sent by the devil, nor are they about Darwin."
    )
    cands = [
        {"word": "devil", "part_of_speech": "noun", "quote": passage},
        {"word": "humour", "part_of_speech": "noun", "quote": passage},
    ]
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {
            "core_testable": [{"item": "devil", "headword": "devil", "channel": "word", "sid": "S-1", "pos": "noun"}],
            "domain_glossary": [
                {"term": "intimations", "gloss": "indirect signs"},
                {"term": "whimsies", "gloss": "fanciful ideas"},
                {"term": "Darwin", "gloss": "English naturalist"},
            ],
        }
        mock_llm_cls.return_value = mock_inst
        res = LE._rerank_vocab_candidates_via_llm(
            passage, cands, target_count=1, passage_cefr="C1", enable_llm_selection=True
        )

    words = [r["word"] for r in res]
    assert "intimation" in words and "intimations" not in words, words
    assert "whimsy" in words and "whimsies" not in words, words
    assert "Darwin" in words, words


def test_vocab_selection_open_discovery_symbolic_phrase_grounding():
    """Open discovery outputs converge via 0-token pedlex.db grounding without leaking broad fragments."""
    passage = (
        "The mosquito passed it on to the rabbits. "
        "By far the more dangerous toxin affects the nerves. "
        "This variety was susceptible to a fatal virus. "
        "The model fails on a day one month away."
    )
    cands = [
        {"word": "susceptible", "part_of_speech": "adjective", "quote": "This variety was susceptible to a fatal virus."},
        {"word": "fatal", "part_of_speech": "adjective", "quote": "This variety was susceptible to a fatal virus."},
    ]
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {
            "core_testable": [
                {"item": "passed it on", "sid": "S-1"},
                {"item": "by far the more", "sid": "S-2"},
                {"item": "susceptible to", "sid": "S-3"},
                {"item": "on a day one month away", "sid": "S-4"},
            ],
            "domain_glossary": [],
        }
        mock_llm_cls.return_value = mock_inst
        res = LE._rerank_vocab_candidates_via_llm(
            passage, cands, target_count=1, passage_cefr="C1", enable_llm_selection=True
        )
        msgs = mock_inst.chat.call_args[0][0]
        assert "WORD CANDIDATES" not in msgs[1]["content"]
        assert "CEFR C1" in msgs[0]["content"]

    by_w = {r["word"]: r for r in res}
    assert "pass on" in by_w and by_w["pass on"]["part_of_speech"] == "phrasal verb", by_w
    assert "by far" in by_w, by_w
    assert "susceptible" in by_w and by_w["susceptible"].get("hint_pattern") == "susceptible to", by_w
    assert "on a day one month away" not in by_w, by_w


def test_three_class_overlapping_vocab_rerank_mapping_and_ordering():
    passage = (
        "Recycling reduces waste and protects natural resources. "
        "Every household uses a computer and metal tools. "
        "Urban landfill sites require strict engineering. "
        "The glacier melted slowly. "
        "Rising atmosphere levels affect weather."
    )
    cands = [
        {"word": "reduce", "part_of_speech": "verb", "quote": "Recycling reduces waste and protects natural resources."},
        {"word": "computer", "part_of_speech": "noun", "quote": "Every household uses a computer and metal tools."},
        {"word": "landfill", "part_of_speech": "noun", "quote": "Urban landfill sites require strict engineering."},
        {"word": "glacier", "part_of_speech": "noun", "quote": "The glacier melted slowly."},
        {"word": "atmosphere", "part_of_speech": "noun", "quote": "Rising atmosphere levels affect weather."},
        {"word": "metal", "part_of_speech": "noun", "quote": "Every household uses a computer and metal tools."},
    ]
    with patch("librarian.llm.LLMClient") as mock_llm_cls:
        mock_inst = MagicMock()
        mock_inst.chat.return_value = {
            "items": [
                {"item": "computer", "sid": "S-2", "roles": ["pedagogical"], "gloss": ""},
                {"item": "reduce", "sid": "S-1", "roles": ["pedagogical", "testable"], "gloss": ""},
                {"item": "landfill", "sid": "S-3", "roles": ["pedagogical", "testable", "domain"], "gloss": "waste burial site"},
                {"item": "glacier", "sid": "S-4", "roles": ["domain"], "gloss": "a large mass of ice"},
                {"item": "atmosphere", "sid": "S-5", "roles": ["pedagogical", "domain"], "gloss": "the mixture of gases around Earth"},
            ]
        }
        mock_llm_cls.return_value = mock_inst
        res = LE._rerank_vocab_candidates_via_llm(
            passage, cands, target_count=3, passage_cefr="A2", enable_llm_selection=True
        )

    by_w = {r["word"].lower(): r for r in res}
    assert by_w["reduce"]["quiz_tier"] == "core_testable"
    assert by_w["reduce"]["vocab_roles"] == ["pedagogical", "testable"]
    assert by_w["landfill"]["quiz_tier"] == "core_testable"
    assert by_w["landfill"]["vocab_roles"] == ["pedagogical", "testable", "domain"]
    assert by_w["computer"]["quiz_tier"] == "pedagogical_only"
    assert by_w["computer"]["vocab_roles"] == ["pedagogical"]
    assert by_w["glacier"]["quiz_tier"] == "domain_glossary"
    assert by_w["atmosphere"]["quiz_tier"] == "domain_glossary"
    # Non-domain count is 3 (== min(target_count=3, 10)), so unpicked filler ('metal') is NOT padded in.
    assert "metal" not in by_w, by_w
    # Ordering: core_testable items strictly precede pedagogical_only and domain_glossary
    order = [r["word"].lower() for r in res]
    assert order.index("reduce") < order.index("computer")
    assert order.index("landfill") < order.index("computer")
    assert order.index("computer") < order.index("glacier")
    assert order.index("computer") < order.index("atmosphere")

    # When non-domain count < min(target_count, 10), domain_glossary must NOT block pedagogical_only backfill.
    with patch("librarian.llm.LLMClient") as mock_llm_cls2:
        mock_inst2 = MagicMock()
        mock_inst2.chat.return_value = {
            "items": [
                {"item": "reduce", "sid": "S-1", "roles": ["pedagogical", "testable"], "gloss": ""},
                {"item": "glacier", "sid": "S-4", "roles": ["domain"], "gloss": "ice mass"},
                {"item": "atmosphere", "sid": "S-5", "roles": ["pedagogical", "domain"], "gloss": "gases"},
            ]
        }
        mock_llm_cls2.return_value = mock_inst2
        res_short = LE._rerank_vocab_candidates_via_llm(
            passage, cands, target_count=3, passage_cefr="A2", enable_llm_selection=True
        )
    by_w_short = {r["word"].lower(): r for r in res_short}
    assert by_w_short["reduce"]["quiz_tier"] == "core_testable"
    assert by_w_short["metal"]["quiz_tier"] == "pedagogical_only"
    assert by_w_short["glacier"]["quiz_tier"] == "domain_glossary"
    assert by_w_short["atmosphere"]["quiz_tier"] == "domain_glossary"


def test_extreme_cefr_overshoot_demotes_core_testable_to_pedagogical_only():
    if LE._is_ldoce_disabled() or not LE._ensure_ldoce_conn():
        return
    passage = "Membership swells when people join the group and try to reduce waste."
    res = LE.extract_deterministic_vocabulary(
        passage,
        syllabus_vocab=["swell", "reduce"],
        target_count=5,
        enable_llm_disambiguation=False,
        passage_cefr="A2",
    )
    by_w = {r["word"].lower(): r for r in res}
    assert "swell" in by_w and by_w["swell"]["quiz_tier"] == "pedagogical_only", by_w
    assert "reduce" in by_w and by_w["reduce"]["quiz_tier"] == "core_testable", by_w


def test_markdown_renderer_preserves_pedagogical_only_in_main_section_and_roundtrips():
    from librarian.processor import WikiProcessor
    from librarian.schemas import VocabularyExtraction, VocabularyItem

    proc = WikiProcessor()
    ext = VocabularyExtraction(
        title="Test Three Class",
        vocabulary=[
            VocabularyItem(
                word="reduce",
                part_of_speech="verb",
                definition="to make something less",
                quoted_sentence="We should reduce waste.",
                example_usage="They reduced costs.",
                quiz_tier="core_testable",
            ),
            VocabularyItem(
                word="computer",
                part_of_speech="noun",
                definition="an electronic machine",
                quoted_sentence="Turn off the computer.",
                example_usage="He bought a computer.",
                quiz_tier="pedagogical_only",
            ),
            VocabularyItem(
                word="landfill",
                part_of_speech="noun",
                definition="a waste burial area",
                quoted_sentence="Send less trash to the landfill.",
                example_usage="The landfill is full.",
                quiz_tier="domain_glossary",
            ),
        ],
    )
    md = proc._format_as_markdown(ext, "vocabulary", "Test_Unit.md")
    assert "# Domain & Background Glossary" in md
    assert md.index("[[reduce]]") < md.index("[[computer]]") < md.index("# Domain & Background Glossary") < md.index("[[landfill]]")
    assert "core_testable" not in md
    assert "pedagogical_only" in md
    assert "domain_glossary" in md

    parsed = LE._normalize_vocab_items_input(md, preserve_slash_slots=True)
    by_w = {p["word"].lower(): p for p in parsed}
    assert by_w["reduce"]["quiz_tier"] == "core_testable"
    assert by_w["computer"]["quiz_tier"] == "pedagogical_only"
    assert by_w["landfill"]["quiz_tier"] == "domain_glossary"


def test_skeleton_builder_prioritizes_core_testable_and_backfills_pedagogical_only():
    if LE._is_ldoce_disabled() or not LE._ensure_ldoce_conn():
        return
    items_enough = [
        {"word": "computer", "part_of_speech": "noun", "definition": "an electronic machine", "quote": "Turn off the computer.", "quiz_tier": "pedagogical_only"},
        {"word": "reduce", "part_of_speech": "verb", "definition": "to make something less", "quote": "We reduce waste.", "quiz_tier": "core_testable"},
        {"word": "recycle", "part_of_speech": "verb", "definition": "to treat used things", "quote": "We recycle paper.", "quiz_tier": "core_testable"},
    ]
    skels_enough = LE.build_precomputed_target_skeletons(
        items_enough, target_count=2, passage_level="A2", skip_single_word_llm_distractors=True
    )
    got_enough = {(s.get("base_headword") or s["target_word"]).lower() for s in skels_enough}
    assert "computer" not in got_enough, got_enough
    assert {"reduce", "recycle"} == got_enough, got_enough

    items_short = [
        {"word": "reduce", "part_of_speech": "verb", "definition": "to make something less", "quote": "We reduce waste.", "quiz_tier": "core_testable"},
        {"word": "metal", "part_of_speech": "noun", "definition": "a solid mineral substance", "quote": "We save metal.", "quiz_tier": "pedagogical_only"},
    ]
    skels_short = LE.build_precomputed_target_skeletons(
        items_short, target_count=2, passage_level="A2", skip_single_word_llm_distractors=True
    )
    got_short = {(s.get("base_headword") or s["target_word"]).lower() for s in skels_short}
    assert {"reduce", "metal"} == got_short, got_short



