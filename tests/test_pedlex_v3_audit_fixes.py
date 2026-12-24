# -*- coding: utf-8 -*-
"""Regression tests for 3 symbolic bugs exposed by the PedLex v3 cross-level benchmark."""

from collections import Counter

from librarian.linguistics import LinguisticEngine
from librarian.linguistics_core.cloze_llm_proposer import SlimClozeProposer
from librarian.linguistics_core.lexical_distractor_proposer import LexicalDistractorProposer
from librarian.linguistics_core.quiz_cloze import ClozeCandidate


def test_proposer_inflects_verb_distractors_for_immersed():
    eng = LinguisticEngine()
    proposer = LexicalDistractorProposer(eng)
    sk = {
        "target_word": "immersed",
        "base_headword": "immerse",
        "part_of_speech": "verb",
        "definition": "to become or make somebody completely involved in something",
        "cloze_slot_frame": "... is ____ in [something]",
        "prescribed_options": ["immersed", "detached", "distracted", "absorbed"],
        "correct_answer_index": 0,
        # Simulate missing verb_form_tag (defaulting to VB)
        "verb_form_tag": "VB",
        "cefr_level": "B2",
    }
    eligible = proposer._collect_eligible([sk], passage_level="B2")
    assert eligible, "immersed should be eligible"
    entry = eligible[0]
    assert entry["vtag"] == "VBN"

    survivors = proposer._filter_candidates(
        raw_siblings=[
            {"word": "ignore", "distinction": "not pay attention vs deeply involved"},
            {"word": "avoid", "distinction": "stay away from vs deeply involved"},
            {"word": "removed", "distinction": "taken away vs deeply involved"},
        ],
        entry=entry,
        banned=set(),
        batch_used=Counter(),
        passage_level="B2",
    )
    lows = {s.lower() for s in survivors}
    assert "ignore" not in lows
    assert "avoid" not in lows
    assert "removeded" not in lows
    assert any(s.endswith("ed") for s in survivors), f"Expected -ed forms, got {survivors}"


def test_intransitive_verb_frame_emits_direct_note():
    eng = LinguisticEngine()
    items = [
        {
            "word": "substitute",
            "pos": "verb",
            "definition": (
                "to take the place of somebody/something else; "
                "to use somebody/something instead of somebody/something else"
            ),
            "quote": "You can substitute for me while I am away.",
            "cefr_level": "C1",
        }
    ]
    sks = eng.build_precomputed_target_skeletons(
        items, target_count=1, passage_level="B2"
    )
    assert sks
    frame = str(sks[0].get("cloze_slot_frame") or "")
    hint = str(sks[0].get("slot_grammar_hint") or sks[0].get("slot_note") or sks[0].get("stem_instruction") or "")
    # If the frame places a preposition directly after ____, the Direct note must forbid a direct object
    import re
    if re.search(r"_{2,}\s+(for|into|to|on|in|at|with|from|about|over|upon|against|through)\b", frame, re.I):
        assert "NO direct object in between" in hint or "NO direct object" in str(sks[0])


def test_slim_cloze_proposer_deduplicates_prepositions():
    eng = LinguisticEngine()
    nlp = eng.get_spacy()
    text = (
        "Intro sentence to start the passage cleanly here. "
        "We listened closely to the guide and walked right on the narrow trail toward the ridge. "
        "Later they pointed directly to the peak and moved smoothly on the wooden bridge over the stream. "
        "Closing sentence wraps up the story cleanly."
    )
    sents = list(nlp(text).sents)

    def _fake_llm(_prompt):
        return {
            "blanks": [
                {
                    "sentence_index": 2,
                    "target_word": "to",
                    "exact_phrase": "listened closely to the guide",
                    "rationale": "bound prep",
                },
                {
                    "sentence_index": 2,
                    "target_word": "on",
                    "exact_phrase": "walked right on the narrow",
                    "rationale": "bound prep",
                },
                {
                    "sentence_index": 3,
                    "target_word": "to",
                    "exact_phrase": "pointed directly to the peak",
                    "rationale": "dup prep",
                },
                {
                    "sentence_index": 3,
                    "target_word": "on",
                    "exact_phrase": "moved smoothly on the wooden",
                    "rationale": "dup prep",
                },
            ]
        }

    cands = SlimClozeProposer.propose_and_filter(
        sents=sents,
        lead_in_idx=0,
        lead_out_idx=len(sents) - 1,
        effective_target=4,
        cefr_level="B1",
        unit_vocab_lemmas=set(),
        unit_vocab_prompts=[],
        unit_grammar_prompts=[],
        candidate_cls=ClozeCandidate,
        enable_llm=True,
        llm_caller=_fake_llm,
    )
    targets = [c.target.lower() for c in cands]
    assert targets.count("to") <= 2
    assert targets.count("on") <= 2

    # audit_cloze_integrity must accept up to 2 distinct-collocate 'to'/'on' open cloze blanks
    from librarian.processor_core.quiz_integrity_gates import QuizIntegrityGatesMixin
    qs = [
        {"target_word": "to", "category": "Collocations", "accepted_answers": ["to"], "question": "____"},
        {"target_word": "on", "category": "Collocations", "accepted_answers": ["on"], "question": "____"},
        {"target_word": "to", "category": "Grammar & Usage", "accepted_answers": ["to"], "question": "____"},
        {"target_word": "on", "category": "Grammar & Usage", "accepted_answers": ["on"], "question": "____"},
    ]
    _flagged, msgs = QuizIntegrityGatesMixin.audit_cloze_integrity({"questions": qs}, passage_text=text)
    assert not any("Duplicate target_word" in m for m in msgs), msgs


def test_over_ceiling_catches_sentence_initial_propn_mistag():
    eng = LinguisticEngine()
    over = eng.over_ceiling_tokens(
        "Arachnids eliminate far more insects than other predators combined.",
        "B1",
        mode="support",
    )
    words = {w.lower() for w, _ in over}
    assert "arachnids" in words, f"Expected sentence-initial 'arachnids' to be flagged, got {over}"
    over_name = eng.over_ceiling_tokens("England has many quiet gardens.", "B1", mode="support")
    assert not any(w.lower() == "england" for w, _ in over_name), over_name


def test_translation_rejects_contradictory_prep_colloc_trap():
    vocab_md = """## [[convert]] verb B2
- **Definition**: to change or make something change from one form, purpose, system, etc. to another
- **Quoted Sentence**: "Big ones. Like pilots. They have converted their desks into cockpits," he said.
- **Example Usage**: They converted the old warehouse into a modern art gallery.
- **Pattern**: *convert something into something*
"""
    bps = LinguisticEngine.build_translation_micro_task_blueprints(
        vocab_content=vocab_md,
        grammar_content="",
        target_count=1,
    )
    rendered = "\n".join(str(b) for b in bps)
    assert "convert from something" not in rendered.lower(), rendered
    assert "*convert of*" not in rendered.lower(), rendered


def test_copula_causative_slash_pattern_drops_shared_object():
    norm = LinguisticEngine.normalize_oald_pattern("be/leave somebody scarred")
    assert norm == "be scarred", f"Expected 'be scarred', got {norm!r}"
    norm2 = LinguisticEngine.normalize_oald_pattern("get/make somebody/something ready")
    assert norm2 == "get ready", f"Expected 'get ready', got {norm2!r}"


def test_cleft_and_extraposition_traps_never_omit_dummy_it():
    import json
    from pathlib import Path

    raw = Path("librarian/data/grammar_profiles.json").read_text(encoding="utf-8")
    assert "omitting dummy subject" not in raw.lower()
    data = json.loads(raw)
    for key in ("cleft_focus", "dummy_it_extraposition"):
        if key in data.get("profiles", {}):
            trap = data["profiles"][key].get("translation_trap", {})
            assert "omitting dummy subject" not in str(trap).lower()
            assert "keeping 'it is/was" in str(trap.get("corruption_step", "")).lower()

    bps = LinguisticEngine.build_translation_micro_task_blueprints(
        vocab_content="",
        grammar_content=(
            "## Cleft Sentences & Rhetorical Focus\n"
            "- **Pattern Formula**: `It + [be] + [Focal Element] + that/who + [Clause]`\n"
            "- **Example**: It was this effort that brought success.\n"
        ),
        target_count=1,
    )
    rendered = "\n".join(str(b) for b in bps).lower()
    assert "omitting dummy subject" not in rendered, rendered


def test_oald_pattern_projection_5_edge_cases():
    proj = LinguisticEngine._project_dictionary_pattern_to_frame
    assert proj("establish somebody/something/yourself in something", "establish", "establish", "verb") == "... ____ [someone/something] in [something]"
    assert proj("retaliate (by doing something/with something)", "retaliate", "retaliate", "verb") == "... ____ by [doing something]"
    assert proj("A is plastered with B", "plaster", "plaster", "verb") == "... [something] is ____ with [something]"
    assert proj("choose A over B", "choose", "choose", "verb") == "... ____ [something] over [something]"
    assert proj("ask if, whether, etc…", "ask", "ask", "verb") == "... ____ whether [clause]"
    assert proj("blurt that…", "blurt", "blurt", "verb") == "... ____ that [clause]"
    assert proj("it is agreed(that)…", "agree", "agree", "verb") == "it is ____ that [clause]"
    assert proj("adv. + named", "named", "named", "verb") is None


def test_oxford_synonyms_2nd_fallback_opposites_and_clean_keys():
    import sqlite3
    from pathlib import Path

    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        return
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    bad = conn.execute(
        "SELECT COUNT(*) FROM oxford_thesaurus WHERE word GLOB '*[^ -~]*'"
    ).fetchone()[0]
    conn.close()
    assert bad == 0, f"Expected 0 non-ASCII junk keys in oxford_thesaurus, found {bad}"

    th = LinguisticEngine.get_ldoce_thesaurus("scarce", pos="adj")
    th_words = {str(x.get("word") or "").lower() for x in th}
    assert th_words & {"low", "short"}, f"Expected Oxford fallback siblings for 'scarce', got {th_words}"

    opps = set(LinguisticEngine.get_oxford_opposites("scarce", pos="adj"))
    assert "plentiful" in opps, f"Expected 'plentiful' in Oxford opposites for 'scarce', got {opps}"

    ants = LinguisticEngine.get_antonyms("ancient", pos="adj")
    assert ants & {"modern", "recent"}, f"Expected Oxford opposites 'modern'/'recent' in get_antonyms('ancient'), got {ants}"


def test_oxford_thesaurus_canonical_entry_pos_integrity():
    import json
    import sqlite3
    from pathlib import Path

    db_path = Path("librarian/data/pedlex.db")
    if not db_path.exists():
        return
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        junk = conn.execute(
            "SELECT COUNT(*) FROM oxford_thesaurus WHERE word LIKE '% / %' OR word GLOB '*[^ -~]*'"
        ).fetchone()[0]
        assert junk == 0, f"Expected 0 junk/non-ASCII keys in oxford_thesaurus, found {junk}"

        def _pos_set(w: str):
            row = conn.execute("SELECT data_json FROM oxford_thesaurus WHERE word = ?", (w,)).fetchone()
            return {r.get("pos") for r in json.loads(row[0])} if row else set()

        for adj in ("arrogant", "absurd", "able", "active", "abrupt", "accurate"):
            ps = _pos_set(adj)
            assert "adjective" in ps and "adverb" not in ps and "noun" not in ps, (adj, ps)

        for vb in ("erupt", "raise"):
            ps = _pos_set(vb)
            assert "verb" in ps and "phrase" not in ps, (vb, ps)

        for adj in ("original", "preliminary"):
            ps = _pos_set(adj)
            assert "adjective" in ps and "determiner" not in ps, (adj, ps)

        arr_row = json.loads(
            conn.execute("SELECT data_json FROM oxford_thesaurus WHERE word = 'arrogant'").fetchone()[0]
        )[0]
        assert "modest" in (arr_row.get("opp_groups") or []), arr_row
        assert "modest" in (arr_row.get("group_opposites") or []), arr_row
    finally:
        conn.close()

    syns, _ants = LinguisticEngine.get_pedlex_and_oxford_synonyms_antonyms("arrogant", pos="a")
    assert syns & {"proud", "pompous", "vain"}, f"Expected synonyms for arrogant(a), got {syns}"


def test_oxford_opposites_sense_scoped_isolation_warm():
    # Prime POS-grouped cache first to guard against cache-shape collision with raw rows
    LinguisticEngine.get_oxford_thesaurus_entries("warm")
    opps_temp = set(LinguisticEngine.get_oxford_opposites("warm", pos="adj", sense_idx=0))
    opps_color = set(LinguisticEngine.get_oxford_opposites("warm", pos="adj", sense_idx=3))
    assert "cold" in opps_temp and "pale" not in opps_temp, opps_temp
    assert "pale" in opps_color and "cold" not in opps_color, opps_color

    syns_color, ants_color = LinguisticEngine.get_pedlex_and_oxford_synonyms_antonyms(
        "warm",
        pos="adjective",
        definition="containing red, orange or yellow, which creates a pleasant, comfortable feeling",
    )
    assert "pale" in ants_color and "cold" not in ants_color, (syns_color, ants_color)
    assert "dark" in syns_color or "mellow" in syns_color, syns_color


def test_oxford_topic_peers_signpost_gating_warm():
    friendly_peers = set(
        LinguisticEngine.get_oxford_topic_peers(
            "warm",
            pos="adj",
            max_cefr="B2",
            signpost="friendly",
            definition="showing kindness and enthusiasm",
        )
    )
    temp_peers = set(
        LinguisticEngine.get_oxford_topic_peers(
            "warm",
            pos="adj",
            max_cefr="B2",
            signpost="at pleasant temperature",
            definition="at a fairly high temperature in a way that is pleasant",
        )
    )
    assert friendly_peers, "Expected non-empty personal-qualities topic peers for warm[friendly]"
    assert not (friendly_peers & {"rainy", "windy", "snowy", "stormy"}), friendly_peers
    assert temp_peers, "Expected non-empty weather topic peers for warm[temperature]"


def test_oald_sensetop_cf_patterns_parsed_and_gaze_placeholder_safe():
    gaze = LinguisticEngine.get_ldoce_entry("gaze") or {}
    gaze_v_pats = [
        p
        for s in (gaze.get("senses") or [])
        if str(s.get("pos") or "").lower().startswith("v")
        for p in (s.get("patterns") or [])
    ]
    assert "+ adv./prep." in gaze_v_pats, f"Expected '+ adv./prep.' in gaze verb patterns, got {gaze_v_pats}"

    abhorrent = LinguisticEngine.get_ldoce_entry("abhorrent") or {}
    abh_pats = [
        p
        for s in (abhorrent.get("senses") or [])
        for p in (s.get("patterns") or [])
    ]
    assert "abhorrent (to somebody)" in abh_pats, f"Expected 'abhorrent (to somebody)' in abhorrent patterns, got {abh_pats}"

    # Pure placeholder '+ adv./prep.' must normalize to empty so it never leaks into a Required Stem Frame
    assert LinguisticEngine.normalize_oald_pattern("+ adv./prep.") == ""
    assert LinguisticEngine.normalize_oald_pattern("abhorrent (to somebody)") == "abhorrent to somebody"


def test_oald_syntactic_variants_alt_parsed_and_filtered():
    from scripts.pedlex_v3.oald_parser import _is_syntactic_variant_pattern

    for good in (
        "cannot/could not abide somebody/something",
        "be composed of something",
        "be burdened with something",
        "across from",
        "absolutely not",
    ):
        assert _is_syntactic_variant_pattern(good), f"Expected True for {good!r}"

    for bad in (
        "the army",
        "the aged",
        "Appeal Court",
        "Act",
        "accommodations",
        "the City (of London)",
    ):
        assert not _is_syntactic_variant_pattern(bad), f"Expected False for {bad!r}"

    abide = LinguisticEngine.get_ldoce_entry("abide") or {}
    abide_v0_pats = abide["senses"][0]["patterns"]
    assert "cannot/could not abide somebody/something" in abide_v0_pats, abide_v0_pats

    composed = LinguisticEngine.get_ldoce_entry("composed") or {}
    assert any("be composed of something" in (s.get("patterns") or []) for s in (composed.get("senses") or []))

    burden = LinguisticEngine.get_ldoce_entry("burden") or {}
    assert any("be burdened with something" in (s.get("patterns") or []) for s in (burden.get("senses") or []))

    # Slashed negative-modal pair must collapse cleanly (never `cannot not ____`)
    assert (
        LinguisticEngine.normalize_oald_pattern("cannot/could not abide somebody/something")
        == "cannot abide somebody/something"
    )
    assert (
        LinguisticEngine._project_dictionary_pattern_to_frame(
            "cannot/could not abide somebody/something", "abide", "abide", "verb"
        )
        == "... cannot ____ [someone/something]"
    )

    from librarian.linguistics_core.lexical_distractor_proposer import LexicalDistractorProposer

    orig_propose = LexicalDistractorProposer.propose_for_skeletons
    LexicalDistractorProposer.propose_for_skeletons = lambda *a, **kw: 0
    try:
        sks = LinguisticEngine.build_precomputed_target_skeletons(
            [
                {
                    "word": "abide",
                    "pos": "verb",
                    "definition": "to dislike somebody/something so much that you hate having to be with or deal with them",
                    "quote": "I can't abide people with no sense of humour.",
                },
                {
                    "word": "brook",
                    "pos": "verb",
                    "definition": "to not allow something",
                    "quote": "She would brook no interference.",
                },
                {
                    "word": "composed",
                    "pos": "adjective",
                    "definition": "to be made or formed from several parts, things or people",
                    "quote": "Water is composed of hydrogen and oxygen.",
                },
            ]
        )
    finally:
        LexicalDistractorProposer.propose_for_skeletons = orig_propose

    by_word = {sk.get("target_word"): sk.get("cloze_slot_frame") for sk in sks}
    assert by_word.get("abide") in ("... could not ____ [someone/something]", "... cannot ____ [someone/something]"), by_word
    assert by_word.get("brook") in ("... not ____ [something]", "... ____ no"), by_word
    assert by_word.get("composed") == "... is ____ of [something]", by_word


def test_oald_register_labels_strictly_sense_level():
    from scripts.pedlex_v3.oald_parser import parse_oald_html_entry

    sample_html = """
    <div class="entry">
      <div class="top-container"><span class="pos">verb</span></div>
      <ol class="senses_multiple">
        <li class="sense" sensenum="1">
          <span class="labels">(formal)</span>
          <span class="def">to keep watch carefully</span>
          <ul class="examples"><li><span class="labels">(informal)</span><span class="x">Keep an eye out.</span></li></ul>
          <span class="un"><span class="labels">(specialist)</span> usage note</span>
        </li>
        <li class="sense" sensenum="2">
          <span class="sensetop"><span class="labels">(literary)</span></span>
          <span class="def">to behold something</span>
          <ul class="examples"><li><span class="labels">(humorous)</span><span class="x">A grand sight.</span></li></ul>
        </li>
      </ol>
    </div>
    """
    parsed = parse_oald_html_entry("watch", sample_html)
    assert parsed["senses"][0]["register"] == "formal"
    assert parsed["senses"][1]["register"] == "literary"

    for word in ("investigate", "manage", "evidence"):
        entry = LinguisticEngine.get_ldoce_entry(word) or {}
        senses = entry.get("senses") or []
        assert senses, word
        regs = [str(s.get("register") or "").strip().lower() for s in senses]
        if word == "investigate":
            assert "informal" not in regs[0], regs
        elif word == "manage":
            assert "humorous" not in regs[1], regs
        elif word == "evidence":
            assert "specialist" not in regs[0], regs

    observe = LinguisticEngine.get_ldoce_entry("observe") or {}
    assert "formal" in str(observe["senses"][0].get("register") or "").lower()


def test_oald_snippet_span_p_collocations_and_slot_frames():
    from scripts.pedlex_v3.oald_parser import parse_oald_html_entry

    infra_html = """
    <div class="entry">
      <div class="top-container"><span class="pos">noun</span></div>
      <ol class="sense_single">
        <li class="sense" sensenum="1">
          <span class="def">the basic systems and services</span>
          <span class="unbox" unbox="snippet">
            <span class="body">
              <span class="p"><span class="eb">Infrastructure</span> is used before these nouns:
                <ul class="collocs_list"><li class="li">improvement</li><li class="li">investment</li></ul>
              </span>
              <span class="p"><span class="eb">Infrastructure</span> is used after these nouns:
                <ul class="collocs_list"><li class="li">distribution</li><li class="li">highway</li><li class="li">…</li></ul>
              </span>
            </span>
          </span>
        </li>
      </ol>
    </div>
    """
    parsed = parse_oald_html_entry("infrastructure", infra_html)
    col = parsed["senses"][0]["collocations"]
    assert col.get("noun_mod") == ["improvement", "investment"], col
    assert col.get("noun_after") == ["distribution", "highway"], col

    unpar = LinguisticEngine.get_ldoce_entry("unparalleled") or {}
    assert "opportunity" in ((unpar["senses"][0].get("collocations") or {}).get("with_nouns") or [])
    infra = LinguisticEngine.get_ldoce_entry("infrastructure") or {}
    infra_col = infra["senses"][0].get("collocations") or {}
    assert "highway" in (infra_col.get("noun_after") or [])
    assert "investment" in (infra_col.get("noun_mod") or [])

    from librarian.linguistics_core.lexical_distractor_proposer import LexicalDistractorProposer

    orig_propose = LexicalDistractorProposer.propose_for_skeletons
    LexicalDistractorProposer.propose_for_skeletons = lambda *a, **kw: 0
    try:
        sks = LinguisticEngine.build_precomputed_target_skeletons(
            [
                {
                    "word": "unparalleled",
                    "part_of_speech": "adjective",
                    "definition": "used to emphasize that something is bigger, better or worse than anything else like it",
                },
                {
                    "word": "infrastructure",
                    "part_of_speech": "noun",
                    "definition": "the basic systems and services that are necessary for a country or an organization to run smoothly, for example buildings, transport and water and power supplies",
                },
            ],
            target_count=2,
            passage_level="C1",
        )
    finally:
        LexicalDistractorProposer.propose_for_skeletons = orig_propose

    by_word = {sk.get("target_word"): sk.get("cloze_slot_frame") for sk in sks}
    assert by_word.get("unparalleled"), by_word
    assert by_word.get("infrastructure"), by_word


def test_pre_inflected_verb_headword_never_emits_base_form_hint():
    sks = LinguisticEngine.build_precomputed_target_skeletons(
        [
            {
                "word": "condensed",
                "part_of_speech": "verb",
                "definition": "to put something such as a piece of writing into fewer words; to put a lot of information into a small space",
                "quote": "The civilization of Greece and the glory of Roman architecture were captured in a condensed non-statement.",
            }
        ],
        target_count=1,
        passage_level="C2",
    )
    assert sks, "Expected skeleton for condensed"
    sk = sks[0]
    mt = str(sk.get("micro_task") or "")
    tw = str(sk.get("target_word") or "").lower()
    if tw != "condense":
        assert "Base-form verb slot" not in mt, mt
        assert "Simple past-tense verb slot" in mt or "Past participle verb slot" in mt, mt
