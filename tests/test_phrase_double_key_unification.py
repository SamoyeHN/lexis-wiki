import pytest
from librarian.linguistics import LinguisticEngine


class TestPhraseDoubleKeyUnification:
    """
    Tests for Step 2: Multi-word phrase double-key collision unification and front-loading.
    Verifies that phrase collisions across PedLex slash groups, WordNet synsets,
    preposition synonym frames, and 1-token-difference clusters are strictly intercepted.
    """

    @pytest.mark.parametrize(
        "phrase1,phrase2",
        [
            ("in light of", "in view of"),
            ("for the sake of", "for the good of"),
            ("bear in mind", "keep in mind"),
            ("show up", "turn up"),
            ("care about", "worry about"),
            ("keep in touch with", "stay in touch with"),
            ("point of view", "standpoint"),
            # Inflected forms
            ("showed up", "turned up"),
            ("cared about", "worried about"),
            ("keeps in mind", "bears in mind"),
            # Possessive variants
            ("come to one's aid", "come to her aid"),
        ],
    )
    def test_phrase_double_key_collisions_positive(self, phrase1: str, phrase2: str):
        is_col, kind = LinguisticEngine.double_key_collision(phrase1, phrase2, pos="phrase")
        assert is_col, f"Expected collision between '{phrase1}' and '{phrase2}', got False ({kind})"

    @pytest.mark.parametrize(
        "phrase1,phrase2",
        [
            ("pros and cons", "bits and pieces"),
            ("peace of mind", "state of mind"),
            ("worry about", "wonder about"),
            ("worry about", "complain about"),
            ("show up", "show off"),
            ("point of view", "field of view"),
        ],
    )
    def test_phrase_double_key_collisions_negative(self, phrase1: str, phrase2: str):
        is_col, kind = LinguisticEngine.double_key_collision(phrase1, phrase2, pos="phrase")
        assert not is_col, f"Unexpected collision between '{phrase1}' and '{phrase2}' ({kind})"

    @pytest.mark.parametrize(
        "phrase,banned_candidates",
        [
            ("worry about", ["care about", "carry out", "take over"]),
            ("show up", ["turn up", "come out"]),
            ("keep in touch with", ["stay in touch with", "be in touch with"]),
            ("high praise", ["a34 a40", "cant abide", "humble abode"]),
        ],
    )
    def test_generate_phrase_distractors_avoids_collisions_and_hardcoded_fallbacks(
        self, phrase: str, banned_candidates: list[str]
    ):
        distractors = LinguisticEngine.generate_phrase_distractors(phrase, count=3)
        assert len(distractors) == 3, f"Expected 3 distractors for {phrase}, got {distractors}"
        for cand in distractors:
            assert cand not in banned_candidates, f"Banned candidate '{cand}' appeared in distractors for '{phrase}'"
            assert not any(ch.isdigit() for ch in cand), f"Candidate '{cand}' contains digits!"
            is_col, kind = LinguisticEngine.double_key_collision(phrase, cand, pos="phrase")
            assert not is_col, f"Collision detected for candidate '{cand}' in distractors for '{phrase}' ({kind})"

    def test_nine_mwu_categories_half_slice(self):
        """
        Verifies SLA Lexical Approach: 9 Multi-Word Unit (MWU) assessment families
        produce precise single-word cloze slots or gracefully delegate to whole-unit assessment.
        """
        le = LinguisticEngine

        # 1. Nominal Genitive Idioms (peace of mind)
        hs_peace = le.collocation_half_slice("peace of mind", "Meditation gave her a deep peace of mind during difficult times.")
        if hs_peace is not None:
            assert hs_peace["target_slot"] == "peace"
            assert hs_peace["cloze_slot_frame"] == "... ____ of mind"
            assert all(d != "peace" for d in hs_peace["distractors"])

        # 2. Prepositional Zero-Article Adverbials (by accident)
        hs_acc = le.collocation_half_slice("by accident", "I found the old letter quite by accident in the drawer.")
        assert hs_acc is not None
        assert hs_acc["target_slot"] == "accident"
        assert hs_acc["cloze_slot_frame"] == "... by ____"
        assert "mishap" in hs_acc["distractors"] or "misfortune" in hs_acc["distractors"]

        # 3. Complex Prepositions (in terms of)
        hs_terms = le.collocation_half_slice("in terms of", "The strategy is effective in terms of long-term growth.")
        assert hs_terms is not None
        assert hs_terms["target_slot"] == "terms"
        assert hs_terms["cloze_slot_frame"] == "... in ____ of"

        # 4. Bare Verbal Idioms (give rise to)
        hs_rise = le.collocation_half_slice("give rise to", "The new policy may give rise to widespread protests.")
        assert hs_rise is not None
        assert hs_rise["target_slot"] == "rise"
        assert hs_rise["cloze_slot_frame"] == "... give ____ to"
        assert "birth" in hs_rise["distractors"] or "way" in hs_rise["distractors"]

        # 5. Phrasal Verbs (shut down)
        hs_shut = le.collocation_half_slice("shut down", "The factory had to shut down after the storm.")
        assert hs_shut is not None
        assert hs_shut["target_slot"] == "down"
        assert hs_shut["cloze_slot_frame"] == "... shut ____"

        # 6. Tripartite Phrasal-Prepositional Verbs (keep in touch with)
        hs_touch = le.collocation_half_slice("keep in touch with", "They promised to keep in touch with each other after graduation.")
        assert hs_touch is not None
        assert hs_touch["target_slot"] == "touch"
        assert hs_touch["cloze_slot_frame"] == "... keep in ____ with"

        # 7. Compound Nouns without attested modifiers: gracefully delegates to whole phrase
        hs_plane = le.collocation_half_slice("passenger plane", "The company purchased a new passenger plane for international routes.")
        assert hs_plane is None
        dists_plane = le.generate_phrase_distractors("passenger plane", count=3)
        assert len(dists_plane) == 3
        assert all(isinstance(d, str) and " " in d for d in dists_plane)

        # 8. Verbless / Evaluative Idioms: gracefully delegates to whole phrase
        hs_hats = le.collocation_half_slice("hats off to", "Hats off to the rescue team for their courageous efforts.")
        assert hs_hats is None
        dists_hats = le.generate_phrase_distractors("hats off to", count=3)
        assert len(dists_hats) == 3
        assert "good luck to" in dists_hats or "good riddance to" in dists_hats

        # 9. Binomials: gracefully delegates to whole phrase
        hs_pros = le.collocation_half_slice("pros and cons", "We weighed the pros and cons before deciding.")
        assert hs_pros is None
        dists_pros = le.generate_phrase_distractors("pros and cons", count=3)
        assert len(dists_pros) == 3
        assert any(
            b in dists_pros for b in ("bits and pieces", "back and forth", "ups and downs", "black and white")
        )

    def test_mwu_phrase_distractors_robustness(self):
        """
        Verifies whole-phrase distractor robustness:
        - 'peace of mind' matches authentic '... of mind' idioms without word family filter false rejection.
        - 'get ahead' excludes passive participles like 'get burned'.
        - 'shut it down' preserves pronominal object symmetry.
        """
        le = LinguisticEngine

        # peace of mind: CEFR ceiling blocks C1 legal jargon 'unsoundness of mind' in A2/B1 items
        dists_peace = le.generate_phrase_distractors("peace of mind", count=3)
        assert len(dists_peace) == 3
        assert "unsoundness of mind" not in dists_peace
        assert "act of god" not in dists_peace
        assert "acres of room" not in dists_peace

        # get ahead particle constraint
        dists_get = le.generate_phrase_distractors("get ahead", count=3)
        assert len(dists_get) == 3
        assert "get burned" not in dists_get
        assert "get burnt" not in dists_get

        # shut it down pronominal mirroring
        dists_shut_it = le.generate_phrase_distractors("shut it down", count=3)
        assert len(dists_shut_it) == 3
        assert all(len(d.split()) == 3 and d.split()[1] == "it" for d in dists_shut_it)

    def test_oald_comma_etc_and_multi_slash_idiom_expansion(self):
        """
        Verifies OALD 10 comma-enumeration (`a, b, etc.`) and multi-slash (`a/b/c`)
        idiom variants expand into `_PHRASE_INDEX_CACHE` and extract cleanly.
        """
        le = LinguisticEngine
        assert le._ensure_in_memory_phrase_index()
        pidx = le._PHRASE_INDEX_CACHE
        for ph in (
            "go to great lengths",
            "go to any lengths",
            "disappear into thin air",
            "vanish into thin air",
            "a blow-by-blow account",
            "a blow-by-blow description",
        ):
            assert pidx.get(ph) == "idiom", f"Missing expanded idiom key: {ph} -> {pidx.get(ph)}"

        exprs = le.extract_deterministic_expressions(
            "The man went to great lengths to prove that the diamonds were real.",
            target_count=5,
            enable_llm_disambiguation=False,
        )
        assert any(e["word"] == "go to great lengths" for e in exprs), exprs

        dists_len = le.generate_phrase_distractors("go to great lengths", count=3)
        assert "go to any lengths" not in dists_len, dists_len
        assert "go to some lengths" not in dists_len, dists_len
        dists_air = le.generate_phrase_distractors("disappear into thin air", count=3)
        assert "vanish into thin air" not in dists_air, dists_air

    def test_phrase_distractors_exclude_pattern_tier_and_oald_artifacts(self):
        import re

        le = LinguisticEngine
        pidx = le._get_phrase_index()

        for phrase in ("no more than", "a hostage to fortune", "to this day", "a little bit"):
            dists = le.generate_phrase_distractors(phrase, count=3)
            for d in dists:
                assert pidx.get(d) != "pattern", f"{phrase}: leaked pattern-tier distractor {d!r}"
                assert "…" not in d and "+" not in d, f"{phrase}: leaked punctuation artifact {d!r}"
                assert not re.search(r"(?:^|\s)[’']s\b", d), f"{phrase}: leaked orphan possessive {d!r}"
                assert not re.search(r"\ban\s+[bcdfgjklmnpqrstvwxyz]", d), f"{phrase}: leaked 'an + consonant' {d!r}"

    def test_prep_led_phrases_do_not_self_leak_in_slot_frame(self, monkeypatch):
        from librarian.config import config

        orig_get = config.get
        monkeypatch.setattr(
            config,
            "get",
            lambda k, default=None: False
            if k in ("enable_llm_lexical_distractors", "enable_llm_distractor_rerank", "enable_llm_vocab_selection", "enable_llm_disambiguation")
            else orig_get(k, default),
        )
        le = LinguisticEngine
        for w, q in (
            ("to this day", "To this day, it has never written a word."),
            ("in the world", "What in the world is that?"),
        ):
            sk = le.build_precomputed_target_skeletons(
                [{"word": w, "part_of_speech": "set phrase", "quote": q}],
                target_count=1,
                passage_level="B1",
            )[0]
            frame = (sk.get("cloze_slot_frame") or "").lower()
            assert w not in frame, f"{w}: leaked outside blank in {frame!r}"

    def test_half_slice_guards_prepositions_and_non_verb_heads(self):
        le = LinguisticEngine
        hs_att = le.collocation_half_slice(
            "be in attendance",
            "Hundreds of guests will be in attendance.",
            pos="set phrase",
        )
        assert not (
            hs_att
            and hs_att.get("slot_type") == "participle_collocator"
            and str(hs_att.get("target_slot") or "").lower() == "in"
        ), hs_att

        hs_new = le.collocation_half_slice(
            "newcomer to",
            "She is a newcomer to the city.",
            pos="collocation",
        )
        assert hs_new is None, hs_new

    def test_classify_expression_type_oald_idiom_teaching_split(self):
        le = LinguisticEngine
        assert le.classify_expression_type("get rid of") == "set phrase"
        assert le.classify_expression_type("to this day") == "set phrase"
        assert le.classify_expression_type("on board") == "set phrase"
        assert le.classify_expression_type("walk away") == "phrasal verb"
        assert le.classify_expression_type("go to great lengths") == "idiom"
        assert le.classify_expression_type("a hostage to fortune") == "idiom"

    def test_verb_the_slot_prep_half_slice(self):
        le = LinguisticEngine
        hs_most = le.collocation_half_slice(
            "make the most of (sth)",
            "It's my first trip abroad so I'm going to make the most of it.",
            pos="collocation",
        )
        assert hs_most is not None
        assert hs_most["slot_type"] == "verb_the_slot_prep"
        assert hs_most["target_slot"].lower() == "most"
        assert hs_most["cloze_slot_frame"] == "... make the ____ of"
        assert "best" not in [d.lower() for d in hs_most["distractors"]]
        assert len(hs_most["distractors"]) == 3

        hs_risk = le.collocation_half_slice(
            "run the risk of",
            "They ran the risk of losing everything.",
            pos="collocation",
        )
        assert hs_risk is not None
        assert hs_risk["slot_type"] == "verb_the_slot_prep"
        assert hs_risk["target_slot"].lower() == "risk"
        assert hs_risk["cloze_slot_frame"] == "... run the ____ of"
        assert len(hs_risk["distractors"]) == 3

    def test_phrase_distractors_block_mild_profanity_and_bad_register(self):
        le = LinguisticEngine
        assert le.is_inappropriate_phrase("beat hell out of")
        dists = le.generate_phrase_distractors("make the most of", count=3)
        for d in dists:
            assert "hell" not in d.lower(), dists

    def test_resolve_item_pos_respects_definition_confirmed_locked_pos(self):
        le = LinguisticEngine
        pos = le.resolve_item_pos(
            "associate",
            "A burst of activity associated with the laying of submarine cables.",
            manual_pos="verb",
            definition="to make a connection between people or things in your mind",
        )
        assert pos == "verb"

    def test_vocab_card_enrichment_filters_generic_error_trap_essay(self):
        le = LinguisticEngine
        enr = le.get_vocab_card_enrichment(
            "reasonable",
            pos="adjective",
            definition="fair, practical, and sensible",
        )
        gb = str(enr.get("grammar_box_note") or "")
        assert "GENERAL WORDS and EXACT WORDS" not in gb
        assert "Murder" not in gb
        assert "Massacre" not in gb

    def test_mwu_core_word_half_slices_families_a_b_c(self):
        le = LinguisticEngine

        # Family A: prepositional verb (dispose of -> ____ of)
        hs_dispose = le.collocation_half_slice(
            "dispose of",
            "He has disposed of his old car.",
            pos="phrasal verb",
        )
        assert hs_dispose is not None
        assert hs_dispose["slot_type"] == "prepositional_verb_head"
        assert hs_dispose["target_slot"].lower() == "disposed"
        assert "____ of" in hs_dispose["cloze_slot_frame"]
        assert len(hs_dispose["distractors"]) == 3

        # Family B: Prep + all + Noun (in all probability -> in all ____)
        hs_prob = le.collocation_half_slice(
            "in all probability",
            "In all probability, the train will be delayed.",
            pos="idiom",
        )
        assert hs_prob is not None
        assert hs_prob["slot_type"] == "prep_all_noun"
        assert hs_prob["target_slot"].lower() == "probability"
        assert hs_prob["cloze_slot_frame"] == "... in all ____"
        assert "weathers" not in [d.lower() for d in hs_prob["distractors"]]
        assert len(hs_prob["distractors"]) == 3

        # Family C: tripartite phrasal-prepositional verb (put up with -> ____ up with)
        hs_put = le.collocation_half_slice(
            "put up with",
            "I cannot put up with this noise any longer.",
            pos="phrasal verb",
        )
        assert hs_put is not None
        assert hs_put["slot_type"] == "tripartite_phrasal_verb_head"
        assert hs_put["target_slot"].lower() == "put"
        assert "____ up with" in hs_put["cloze_slot_frame"]
        for bad in ("bound", "fed"):
            assert bad not in [d.lower() for d in hs_put["distractors"]]
        assert len(hs_put["distractors"]) == 3

        # Sparse Family C stays whole-phrase (returns None)
        hs_look_fwd = le.collocation_half_slice(
            "look forward to",
            "I look forward to hearing from you.",
            pos="phrasal verb",
        )
        assert hs_look_fwd is None, hs_look_fwd

    def test_vocab_context_unit_headwords_no_duplicate_base_headword(self, monkeypatch):
        from librarian.processor_core import quiz_prompt_context as qpc

        stub_skeletons = [
            {
                "target_word": "disposed",
                "base_headword": "dispose of",
                "part_of_speech": "set phrase",
                "definition": "to get rid of something",
                "cloze_slot_frame": "... ____ of",
                "prescribed_options": ["disposed", "retained", "arranged", "arrayed"],
                "correct_answer_index": 0,
                "distractor_mechanisms": {},
                "authentic_example": "He has disposed of his old car.",
            },
            {
                "target_word": "probability",
                "base_headword": "in all probability",
                "part_of_speech": "set phrase",
                "definition": "very likely",
                "cloze_slot_frame": "... in all ____",
                "prescribed_options": ["certainty", "frequency", "probability", "impossibility"],
                "correct_answer_index": 2,
                "distractor_mechanisms": {},
                "authentic_example": "In all probability, it will rain.",
            },
            {
                "target_word": "put",
                "base_headword": "put up with",
                "part_of_speech": "set phrase",
                "definition": "to tolerate something unpleasant",
                "cloze_slot_frame": "... ____ up with",
                "prescribed_options": ["put", "catch", "come", "follow"],
                "correct_answer_index": 0,
                "distractor_mechanisms": {},
                "authentic_example": "I cannot put up with this noise.",
            },
        ]
        monkeypatch.setattr(
            LinguisticEngine,
            "build_precomputed_target_skeletons",
            classmethod(lambda cls, *a, **kw: [dict(s) for s in stub_skeletons]),
        )

        class _StubProc:
            @staticmethod
            def _sanitize_vocab_for_quiz(_raw):
                return "", [], []

            @staticmethod
            def _render_llm_surface_frame(frame_str, _spec):
                return frame_str, []

        ctx = qpc.QuizPromptContext()
        qpc._build_vocabulary_context(
            _StubProc(),
            {"content": "", "cefr_level": "B2"},
            count=3,
            ctx=ctx,
        )
        assert ctx.unit_headwords == ["disposed", "probability", "put"]

    def test_cease_dual_pattern_no_false_gerund_trap(self):
        traps = LinguisticEngine.get_word_error_traps("cease", pos="v")
        for t in traps:
            assert "never a bare '-ing' gerund" not in str(t.get("rule_note") or "").lower(), t
            assert "cease doing something" not in str(t.get("bad_example") or "").lower(), t

    def test_demand_pos_locked_and_cross_ref_stripped(self):
        le = LinguisticEngine
        quote = (
            "The great advantage of taking medicine is that it makes no demands on the taker "
            "beyond that of putting up for a moment with a disgusting taste, and that is what "
            "all patients demand of their doctors -- to be cured at no inconvenience to themselves."
        )
        defn = "things that somebody/something makes you do, especially things that are difficult, make you tired, worried, etc."
        assert le.resolve_item_pos("demand", quote, manual_pos="noun", definition=defn) == "noun"

        enr = le.get_vocab_card_enrichment("demand", pos="noun", definition=defn, quote=quote)
        gb = str(enr.get("grammar_box_note") or "")
        assert "see note at" not in gb.lower(), gb
        assert "⇨" not in gb, gb

    def test_phrase_cefr_fallback_floor_b1(self):
        le = LinguisticEngine
        assert le.get_word_cefr("put up with", default="B1") == "B1"
        assert le.get_word_cefr("dispose of", default="B1") in ("C1", "C2")
        assert le.get_word_cefr("in all probability", default="B1") == "B2"

    def test_rule9_relaxes_non_scalar_adj_noun_compounds(self):
        le = LinguisticEngine
        hs_maiden = le.collocation_half_slice(
            "maiden voyage",
            "The ship sank on her maiden voyage in 1628.",
            pos="phrase",
        )
        assert hs_maiden is not None
        assert hs_maiden["slot_type"] == "compound_noun_modifier"
        assert hs_maiden["target_slot"].lower() == "maiden"
        assert hs_maiden["cloze_slot_frame"] == "... ____ voyage"
        assert len(hs_maiden["distractors"]) == 3

        hs_plane = le.collocation_half_slice(
            "passenger plane",
            "The company purchased a new passenger plane for international routes.",
            pos="phrase",
        )
        assert hs_plane is None

    def test_attributive_only_trap_uses_an_for_vowel_initial(self):
        traps = LinguisticEngine.get_word_error_traps("imperial", pos="adjective")
        for t in traps:
            assert "a imperial" not in str(t.get("good_example") or "").lower(), t

    def test_unless_conditional_does_not_emit_if_only_formula(self):
        sent = (
            "The majority of the patients feel that they have not received adequate treatment "
            "unless they are able to carry home some tangible remedy."
        )
        items = LinguisticEngine.extract_deterministic_grammar(
            sent,
            sentence_pool={"S-1": sent},
            target_count=5,
            enable_llm_review=False,
        )
        for it in items:
            if it.get("profile_id") == "conditional_clause_if":
                assert it.get("pattern_formula") != "If + [Clause], [Subject] + [VP]", it

    def test_deposit_pattern_brackets_adv_prep_and_trace_no_synthetic_the(self):
        le = LinguisticEngine
        enr = le.get_vocab_card_enrichment(
            "deposit",
            pos="verb",
            definition="to put or lay somebody/something down in a particular place",
        )
        pat_note = str(enr.get("pattern_note") or "")
        assert "+ adv./prep." not in pat_note.lower(), pat_note
        if "adv./prep." in pat_note.lower():
            assert "+ [adv./prep.]" in pat_note.lower(), pat_note

        sks = le.build_precomputed_target_skeletons(
            [
                {
                    "word": "trace",
                    "part_of_speech": "noun",
                    "definition": "a mark, an object or a sign that shows that somebody/something existed or was present",
                    "quote": "Police searched the area but found no trace of the escaped prisoners.",
                }
            ],
            target_count=1,
            passage_level="B2",
        )
        if sks:
            frame = str(sks[0].get("cloze_slot_frame") or "")
            assert frame != "... the ____ of", sks[0]

    def test_plural_noun_subj_verb_keeps_base_form(self):
        sks = LinguisticEngine.build_precomputed_target_skeletons(
            [
                {
                    "word": "remains",
                    "part_of_speech": "noun",
                    "definition": "[formal] the body of a dead person or animal",
                    "quote": "Her remains lie in an unmarked grave.",
                }
            ],
            target_count=1,
            passage_level="C1",
        )
        assert sks
        frame = str(sks[0].get("cloze_slot_frame") or "")
        assert "____ lay" not in frame.lower(), sks[0]

    def test_half_slice_guards_function_phrases_and_adds_prep_the_noun_prep(self):
        le = LinguisticEngine
        for ph, sent in (
            ("after all", "After all, he tried his best."),
            ("above all", "Above all, keep calm."),
            ("as well", "She speaks French as well."),
            ("at once", "He left the room at once."),
            ("at least", "It will take at least two hours."),
            ("out of date", "This passport is out of date."),
            ("all of a sudden", "All of a sudden, the lights went out."),
            ("a fish out of water", "He felt like a fish out of water."),
        ):
            assert le.collocation_half_slice(ph, sent, pos="set phrase") is None, ph

        hs_ab = le.collocation_half_slice("in abundance", "Food grew in abundance there.", pos="set phrase")
        if hs_ab is not None:
            assert hs_ab["distractors"] != ["rest", "peace", "comfort"], hs_ab

        hs_most = le.collocation_half_slice(
            "make the most of",
            "We should make the most of this opportunity.",
            pos="collocation",
        )
        assert hs_most is not None
        assert "acquaintance" not in [d.lower() for d in hs_most["distractors"]], hs_most

        hs_verge = le.collocation_half_slice(
            "on the verge of",
            "The company was on the verge of collapse.",
            pos="idiom",
        )
        assert hs_verge is not None
        assert hs_verge["slot_type"] == "prep_the_noun_prep"
        assert hs_verge["cloze_slot_frame"] == "... on the ____ of"
        assert len(hs_verge["distractors"]) == 3

    def test_discourse_connector_distractors_and_phrase_hygiene(self):
        le = LinguisticEngine
        assert le.is_inappropriate_phrase("end it all") is True

        d_after = le.generate_phrase_distractors("after all", count=3)
        assert len(d_after) == 3
        for bad in ("at risk", "under pressure", "on purpose"):
            assert bad not in d_after, d_after

        for ph in ("first of all", "all in all"):
            ds = le.generate_phrase_distractors(ph, count=3)
            assert "end it all" not in ds, ds
            assert "that’s about all" not in ds and "that's about all" not in ds, ds

        d_ntm = le.generate_phrase_distractors("not to mention", count=3)
        assert "honour-bound to do" not in d_ntm and "dead to rights" not in d_ntm, d_ntm

        d_rid = le.generate_phrase_distractors("get rid of", count=3)
        assert "conjure from of" not in d_rid, d_rid

    def test_plural_noun_surface_never_emits_gram_uncountable_trap(self):
        le = LinguisticEngine
        traps_pl = le.get_word_error_traps("whimsies", pos="noun")
        assert not any(t.get("trap_type") == "GRAM_UNCOUNTABLE" for t in traps_pl), traps_pl
        traps_sg = le.get_word_error_traps("whimsy", pos="noun")
        assert any(t.get("trap_type") == "GRAM_UNCOUNTABLE" for t in traps_sg), traps_sg


