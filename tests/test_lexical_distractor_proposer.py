"""Hermetic unit tests for batched LexicalDistractorProposer and its symbolic gates."""

import json

from librarian.linguistics_core import quiz_distractor_rerank
from librarian.linguistics_core.lexical_distractor_proposer import LexicalDistractorProposer


class _StubEngine:
    def __init__(self, *, disable_ldoce=False):
        self.disable_ldoce = disable_ldoce
        self.ldoce_entries = {
            "receipt": {"pos": "noun", "pos_all": "noun"},
            "catalogue": {"pos": "noun", "pos_all": "noun"},
            "ticket": {"pos": "noun", "pos_all": "noun"},
            "invoice": {"pos": "noun", "pos_all": "noun"},
            "voucher": {"pos": "noun", "pos_all": "noun"},
            "label": {"pos": "noun", "pos_all": "noun"},
            "luggage": {"pos": "noun", "pos_all": "noun"},
            "equipment": {"pos": "noun", "pos_all": "noun"},
            "clothing": {"pos": "noun", "pos_all": "noun"},
            "jewellery": {"pos": "noun", "pos_all": "noun"},
            "passport": {"pos": "noun", "pos_all": "noun"},
            "dilemma": {"pos": "noun", "pos_all": "noun"},
            "incident": {"pos": "noun", "pos_all": "noun"},
            "proposal": {"pos": "noun", "pos_all": "noun"},
            "procedure": {"pos": "noun", "pos_all": "noun"},
            "constraint": {"pos": "noun", "pos_all": "noun"},
            "objective": {"pos": "noun", "pos_all": "noun"},
            "resource": {"pos": "noun", "pos_all": "noun"},
            "deadline": {"pos": "noun", "pos_all": "noun"},
            "shelter": {"pos": "noun", "pos_all": "noun"},
            "factory": {"pos": "noun", "pos_all": "noun"},
            "probe": {"pos": "verb", "pos_all": "verb|noun"},
            "carbonated": {"pos": "adjective", "pos_all": "adjective"},
            "still": {"pos": "adjective", "pos_all": "adverb|adjective"},
            "purify": {"pos": "verb", "pos_all": "verb"},
            "filter": {"pos": "verb", "pos_all": "verb|noun"},
            "clean": {"pos": "adjective", "pos_all": "adjective"},
            "afraid": {"pos": "adjective", "pos_all": "adjective"},
            "reliable": {"pos": "adjective", "pos_all": "adjective"},
            "dependable": {"pos": "adjective", "pos_all": "adjective"},
            "secure": {"pos": "adjective", "pos_all": "adjective|verb"},
            "analogous": {"pos": "adjective", "pos_all": "adjective"},
            "mild": {"pos": "adjective", "pos_all": "adjective"},
            "gentle": {"pos": "adjective", "pos_all": "adjective"},
            "quiet": {"pos": "adjective", "pos_all": "adjective"},
            "partial": {"pos": "adjective", "pos_all": "adjective"},
            "bare": {"pos": "adjective", "pos_all": "adjective"},
            "scarce": {"pos": "adjective", "pos_all": "adjective"},
            "slight": {"pos": "adjective", "pos_all": "adjective"},
            "very": {"pos": "adverb", "pos_all": "adverb"},
            "fiercely": {"pos": "adverb", "pos_all": "adverb"},
            "wholly": {"pos": "adverb", "pos_all": "adverb"},
            "seldom": {"pos": "adverb", "pos_all": "adverb"},
            "thus": {"pos": "adverb", "pos_all": "adverb"},
            "sterilize": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[transitive]"}]},
            "contaminate": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[transitive]"}]},
            "infect": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[transitive]"}]},
            "corrupt": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[transitive]"}]},
            "smash": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[transitive]"}]},
            "repair": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[transitive]"}]},
            "restore": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[transitive]"}]},
            "polish": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[transitive]"}]},
            "decline": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[intransitive]"}]},
            "improve": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[intransitive, transitive]"}]},
            "recover": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[intransitive, transitive]"}]},
            "advance": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[intransitive, transitive]"}]},
            "specialize": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[intransitive]"}]},
            "beware": {"pos": "verb", "pos_all": "verb"},
            "trust": {"pos": "verb", "pos_all": "verb"},
            "commercialize": {"pos": "verb", "pos_all": "verb"},
            "pending": {"pos": "preposition", "pos_all": "preposition|adjective"},
            "despite": {"pos": "preposition", "pos_all": "preposition"},
            "given": {"pos": "preposition", "pos_all": "preposition|adjective"},
            "alongside": {"pos": "preposition", "pos_all": "preposition|adverb"},
            "during": {"pos": "preposition", "pos_all": "preposition"},
            "until": {"pos": "preposition", "pos_all": "preposition|conjunction"},
            "without": {"pos": "preposition", "pos_all": "preposition"},
            "ivory": {"pos": "noun", "pos_all": "noun"},
        }
        self._PREDICATIVE_ONLY_ADJS = {"afraid", "asleep", "alive"}
        self.function_words = {"thus", "however", "despite", "given", "alongside"}
        self.uncountables = {"luggage", "equipment", "clothing", "jewellery", "guidance", "information"}
        self.cefr_fail = {"invoice", "rareword"}
        self.synonyms = {"receipt": {"voucher"}, "voucher": {"receipt"}}
        self.double_keys = {("dilemma", "challenge")}
        self.cefr_map = {"receipt": "B1", "luggage": "A2", "dilemma": "C1", "constraint": "C1"}

    def _is_ldoce_disabled(self):
        return self.disable_ldoce

    def get_ldoce_entry(self, word):
        return self.ldoce_entries.get(word.lower())

    def lemma_of(self, word):
        w = word.lower()
        return w[:-1] if w.endswith("s") and w[:-1] in self.ldoce_entries else w

    def is_morphological_plural_noun(self, word):
        w = word.lower()
        return w.endswith("s") and w[:-1] in self.ldoce_entries

    def _lexicon_profile(self, word):
        lvl = self.cefr_map.get(word.lower(), "B2")
        return (True, False, lvl, word.lower())

    def _is_primarily_uncountable_noun(self, word):
        return word.lower() in self.uncountables

    def _is_primarily_countable_noun(self, word):
        return word.lower() not in self.uncountables

    def are_same_word_family(self, w1, w2):
        return False

    def shares_derivational_root(self, w1, w2):
        return False

    def can_pluralize_noun_distractor(self, word):
        return word.lower() not in self.uncountables

    def pluralize_noun(self, word):
        return f"{word}s"

    def is_cefr_compliant_distractor(self, candidate, target, passage_level=None):
        base = candidate[:-1] if candidate.endswith("s") and candidate[:-1] in self.ldoce_entries else candidate
        return base.lower() not in self.cefr_fail

    def get_synonyms(self, word):
        return self.synonyms.get(word.lower(), set())

    def double_key_collision(self, target, distractor, anchor=None, anchor_type=None, pos=None, quote=None, definition=None):
        return ((target.lower(), distractor.lower()) in self.double_keys, "stub")

    def is_function_word(self, word):
        return word.lower() in self.function_words

    def _inflect_verb(self, verb, tag):
        v = verb.lower()
        if tag in ("VBD", "VBN"):
            return f"{v}d" if v.endswith("e") else f"{v}ed"
        if tag == "VBG":
            return f"{v[:-1]}ing" if v.endswith("e") else f"{v}ing"
        if tag == "VBZ":
            return f"{v}es" if v.endswith(("s", "sh", "ch", "x", "z")) else f"{v}s"
        return v


def _make_skeleton(
    word="receipt",
    *,
    pos="noun",
    frame="Keep a ____ in case of return.",
    quote="Keep a receipt in case you need to return the item.",
    definition="a piece of paper showing payment",
    options=None,
    anchor_type="collocation",
    mechanisms=None,
):
    opts = options or [word, "refusal", "margin", "debt"]
    return {
        "target_word": word,
        "base_headword": word.rstrip("s") if word == "constraints" else word,
        "part_of_speech": pos,
        "anchor_type": anchor_type,
        "context_anchor": None,
        "definition": definition,
        "authentic_example": quote,
        "cloze_slot_frame": frame,
        "prescribed_options": opts,
        "correct_answer_index": 0,
        "distractor_mechanisms": mechanisms or {o: "ldoce_thesaurus" for o in opts[1:]},
        "micro_task": f"- Required Stem Frame: {frame}\n- Prescribed Options: [{', '.join(opts)}]",
    }


def test_proposer_applies_four_gates_and_syncs_an_and_micro_task():
    engine = _StubEngine()
    calls = []

    def stub_llm(messages):
        calls.append(messages)
        return {
            "items": [
                {
                    "id": 1,
                    "word": "receipt",
                    "siblings": [
                        {"word": "voucher"},      # rejected: synonym collision
                        {"word": "invoice"},      # rejected: CEFR fail
                        {"word": "madeupword"},   # rejected: not LDOCE noun
                        {"word": "guidance"},     # rejected: uncountable for countable target
                        {"word": "envelope_no"},  # rejected: non-alpha underscore
                        {"word": "ticket"},       # PASS #1 (consonant initial)
                        {"word": "catalogue"},    # PASS #2
                        {"word": "objective"},    # rejected: leaked batch_target_word
                        {"word": "label"},        # PASS #3
                    ],
                }
            ]
        }

    sk = _make_skeleton(
        "receipt",
        frame="Keep a ____ before leaving.",
        quote="Keep a receipt before leaving.",
    )
    proposer = LexicalDistractorProposer(engine, llm_client=stub_llm)
    updated = proposer.propose_for_skeletons(
        [sk],
        passage_level="B1",
        batch_target_words={"objective"},
        enabled=True,
    )

    assert updated == 1
    assert len(calls) == 1
    assert "Keep a ____ before leaving." in calls[0][1]["content"]
    assert sk["prescribed_options"] == ["receipt", "ticket", "catalogue", "label"]
    assert all(m == "llm_noun_taxonomy" for m in sk["distractor_mechanisms"].values())

    # Now verify mixed vowel/consonant triggers `a(n)` normalization in frame & micro_task
    engine2 = _StubEngine()

    def stub_llm_vowel(_msgs):
        return {
            "items": [
                {
                    "id": 1,
                    "word": "dilemma",
                    "siblings": [
                        {"word": "challenge"},  # rejected: double_key_collision
                        {"word": "incident"},   # vowel initial -> triggers a(n)
                        {"word": "proposal"},
                        {"word": "procedure"},
                    ],
                }
            ]
        }

    sk2 = _make_skeleton("dilemma", frame="They faced a ____ today.", quote="They faced a dilemma today.")
    updated2 = LexicalDistractorProposer(engine2, llm_client=stub_llm_vowel).propose_for_skeletons(
        [sk2], passage_level="C1", enabled=True
    )
    assert updated2 == 1
    assert sk2["prescribed_options"] == ["dilemma", "incident", "proposal", "procedure"]
    assert sk2["cloze_slot_frame"] == "They faced a(n) ____ today."
    assert "- Required Stem Frame: They faced a(n) ____ today." in sk2["micro_task"]
    assert "- Prescribed Options: [dilemma, incident, proposal, procedure]" in sk2["micro_task"]


def test_proposer_uk_spelling_norm_and_partial_symbolic_blending():
    engine = _StubEngine()

    def stub_llm(_msgs):
        return {
            "items": [
                {
                    "id": 1,
                    "word": "luggage",
                    "siblings": [
                        {"word": "passport"},  # rejected: countable for uncountable target
                        {"word": "jewelry"},   # normalized to UK `jewellery` -> PASS #1
                        {"word": "equipment"}, # PASS #2
                    ],
                }
            ]
        }

    sk = _make_skeleton(
        "luggage",
        frame="Do not leave ____ unattended.",
        quote="Do not leave luggage unattended.",
        options=["luggage", "clothing", "guidance", "information"],
    )
    updated = LexicalDistractorProposer(engine, llm_client=stub_llm).propose_for_skeletons(
        [sk], passage_level="A2", enabled=True
    )
    assert updated == 1
    # 2 LLM survivors + top symbolic fallback (`clothing`)
    assert sk["prescribed_options"] == ["luggage", "jewellery", "equipment", "clothing"]
    assert sk["distractor_mechanisms"]["jewellery"] == "llm_noun_taxonomy"
    assert sk["distractor_mechanisms"]["equipment"] == "llm_noun_taxonomy"


def test_proposer_plural_inflection_and_pos_all_recovery():
    engine = _StubEngine()

    def stub_llm(_msgs):
        return {
            "items": [
                {
                    "id": 1,
                    "word": "constraint",
                    "siblings": [
                        {"word": "equipment"}, # rejected: cannot pluralize uncountable
                        {"word": "objective"},
                        {"word": "resource"},
                        {"word": "deadline"},
                    ],
                }
            ]
        }

    sk = _make_skeleton(
        "constraints",
        frame="New ____ limit the design.",
        quote="New constraints limit the design.",
    )
    updated = LexicalDistractorProposer(engine, llm_client=stub_llm).propose_for_skeletons(
        [sk], passage_level="C1", enabled=True
    )
    assert updated == 1
    assert sk["prescribed_options"] == ["constraints", "objectives", "resources", "deadlines"]
    # Verify pos_all ("verb|noun") recognizes `probe` as LDOCE noun
    assert LexicalDistractorProposer(engine)._is_ldoce_noun("probe") is True


def test_proposer_skips_protected_frames_and_survives_llm_errors():
    engine = _StubEngine()

    def broken_llm(_msgs):
        raise RuntimeError("Ollama offline")

    sk_partitive = _make_skeleton("piece", anchor_type="partitive")
    sk_valency = _make_skeleton(
        "access",
        frame="... ____ to clean water ...",
        mechanisms={"entry": "preposition_valency"},
    )
    sk_normal = _make_skeleton(
        "receipt",
        frame="Keep a ____ of the receipt.",
        anchor_type="prep",
    )

    assert (
        LexicalDistractorProposer(engine, llm_client=broken_llm).propose_for_skeletons(
            [sk_partitive, sk_valency, sk_normal], enabled=True
        )
        == 0
    )
    assert sk_normal["prescribed_options"] == ["receipt", "refusal", "margin", "debt"]

    eligible = LexicalDistractorProposer(engine, llm_client=broken_llm)._collect_eligible(
        [sk_partitive, sk_valency, sk_normal], "B2"
    )
    assert [e["target_word"] for e in eligible] == ["receipt"]
    assert "llm_noun_taxonomy" in quiz_distractor_rerank._PROTECTED_MECHANISM_FRAGMENTS
    assert "llm_adj_taxonomy" in quiz_distractor_rerank._PROTECTED_MECHANISM_FRAGMENTS


def test_proposer_handles_adjectives_participial_stems_and_position_gates():
    engine = _StubEngine()

    def stub_llm(_msgs):
        return {
            "items": [
                {
                    "id": 1,
                    "word": "carbonated",
                    "siblings": [
                        {"word": "afraid"},     # rejected: predicative_only_adj in attributive slot
                        {"word": "purified"},   # accepted via `purify` verb stem in LDOCE
                        {"word": "filtered"},   # accepted via `filter` verb stem in LDOCE
                        {"word": "still"},      # accepted (LDOCE adjective + noun pos_all)
                    ],
                },
                {
                    "id": 2,
                    "word": "suspect",
                    "siblings": [
                        {"word": "reliable"},
                        {"word": "dependable"},
                        {"word": "secure"},
                    ],
                },
            ]
        }

    sk_carb = _make_skeleton(
        "carbonated",
        pos="adjective",
        frame="... a glass of ____ water",
        quote="He poured a glass of carbonated water.",
        options=["carbonated", "conceited", "disappointed", "discouraged"],
    )
    sk_susp = _make_skeleton(
        "suspect",
        pos="adj",
        frame="... sounded ____",
        quote="The engine sounded suspect.",
        options=["suspect", "upright", "illegal", "rhythmic"],
    )
    sk_analogous = _make_skeleton(
        "analogous",
        pos="adj",
        frame="... are ____ with",
        quote="Findings are analogous with earlier tests.",
        anchor_type="prep",
    )
    sk_eager_inf = _make_skeleton(
        "eager",
        pos="adj",
        frame="... was ____ to [verb]",
        quote="He was eager to learn.",
    )
    sk_grad = _make_skeleton(
        "impossible",
        pos="adj",
        frame="... virtually ____",
        quote="It was virtually impossible.",
        mechanisms={"m": "gradability"},
    )

    proposer = LexicalDistractorProposer(engine, llm_client=stub_llm)
    elig = proposer._collect_eligible([sk_carb, sk_susp, sk_analogous, sk_eager_inf, sk_grad], "B2")
    assert [(e["target_word"], e.get("syntax_mode"), e.get("syntax_prep")) for e in elig] == [
        ("carbonated", None, None),
        ("suspect", None, None),
        ("analogous", "prep", "with"),
    ]

    updated = proposer.propose_for_skeletons(
        [sk_carb, sk_susp, sk_analogous, sk_eager_inf, sk_grad],
        passage_level="B2",
        enabled=True,
    )

    assert updated == 2
    assert sk_carb["prescribed_options"] == ["carbonated", "purified", "filtered", "still"]
    assert all(m == "llm_adj_taxonomy" for m in sk_carb["distractor_mechanisms"].values())
    assert sk_susp["prescribed_options"] == ["suspect", "reliable", "dependable", "secure"]
    assert all(m == "llm_adj_taxonomy" for m in sk_susp["distractor_mechanisms"].values())
    # Protected adj skeletons untouched; hybrid analogous gets no stub items so fallback stays intact
    assert sk_analogous["prescribed_options"] == ["analogous", "refusal", "margin", "debt"]
    assert sk_eager_inf["prescribed_options"] == ["eager", "refusal", "margin", "debt"]
    assert sk_grad["prescribed_options"] == ["impossible", "refusal", "margin", "debt"]
    assert "llm_adv_taxonomy" in quiz_distractor_rerank._PROTECTED_MECHANISM_FRAGMENTS


def test_proposer_handles_adverbs_ly_stems_scalar_clash_and_inversion_protection():
    engine = _StubEngine()

    def stub_llm(_msgs):
        return {
            "items": [
                {
                    "id": 1,
                    "word": "fiercely",
                    "siblings": [
                        {"word": "mildly"},    # via LDOCE adj `mild`
                        {"word": "gently"},    # via LDOCE adj `gentle` (-le -> -ly)
                        {"word": "quietly"},   # via LDOCE adj `quiet`
                        {"word": "partially"}, # via LDOCE adj `partial`
                    ],
                },
                {
                    "id": 2,
                    "word": "wholly",
                    "siblings": [
                        {"word": "very"},       # rejected: scalar adverb modifying extreme adj `impossible`
                        {"word": "roughlyly"},  # rejected: typo / not LDOCE adverb
                        {"word": "partially"},
                        {"word": "barely"},
                        {"word": "scarcely"},
                    ],
                },
            ]
        }

    # Add `gentle` as adverb entry or fix stem test with `quietly`, `mildly`, `barely`
    sk_manner = _make_skeleton(
        "fiercely",
        pos="adverb",
        frame="He stared ____ at the screen.",
        quote="He stared fiercely at the screen.",
        options=["fiercely", "gently", "violently", "badly"],
    )
    sk_degree = _make_skeleton(
        "wholly",
        pos="adv",
        frame="It is ____ impossible to verify.",
        quote="It is wholly impossible to verify.",
        options=["wholly", "partially", "importantly", "wildly"],
    )
    sk_inv = _make_skeleton(
        "seldom",
        pos="adv",
        frame="... ____ have i read ...",
        quote="Seldom have I read such an essay.",
    )
    sk_func = _make_skeleton(
        "thus",
        pos="adv",
        frame="... ____ reducing waste ...",
        quote="Thus reducing waste across plants.",
    )
    sk_grad = _make_skeleton(
        "virtually",
        pos="adv",
        frame="... ____ impossible ...",
        quote="It was virtually impossible.",
        anchor_type="gradability",
    )

    updated = LexicalDistractorProposer(engine, llm_client=stub_llm).propose_for_skeletons(
        [sk_manner, sk_degree, sk_inv, sk_func, sk_grad],
        passage_level="B2",
        enabled=True,
    )

    assert updated == 2
    assert sk_manner["prescribed_options"] == ["fiercely", "mildly", "gently", "quietly"]
    assert all(m == "llm_adv_taxonomy" for m in sk_manner["distractor_mechanisms"].values())
    assert sk_degree["prescribed_options"] == ["wholly", "partially", "barely", "scarcely"]
    assert all(m == "llm_adv_taxonomy" for m in sk_degree["distractor_mechanisms"].values())
    # Protected adverb skeletons untouched
    assert sk_inv["prescribed_options"] == ["seldom", "refusal", "margin", "debt"]
    assert sk_func["prescribed_options"] == ["thus", "refusal", "margin", "debt"]
    assert sk_grad["prescribed_options"] == ["virtually", "refusal", "margin", "debt"]


def test_double_key_collision_checks_ly_adverb_base_adjectives():
    from librarian.linguistics import LinguisticEngine

    assert LinguisticEngine.double_key_collision("fiercely", "violently", pos="adv") == (
        True,
        "double_key_slot",
    )
    assert LinguisticEngine.double_key_collision("fiercely", "gently", pos="adv") == (
        False,
        "none",
    )
    assert LinguisticEngine.double_key_collision("fiercely", "mildly", pos="adv") == (
        False,
        "none",
    )


def test_proposer_handles_pure_semantic_verbs_transitivity_inflection_and_guards():
    engine = _StubEngine()
    captured = []

    def stub_llm(msgs):
        captured.append(msgs[1]["content"])
        return {
            "items": [
                {
                    "id": 1,
                    "word": "sterilize",
                    "siblings": [
                        {"word": "specialize"},  # rejected: intransitive-only for transitive target
                        {"word": "contaminate"},
                        {"word": "infect"},
                        {"word": "corrupt"},
                    ],
                },
                {
                    "id": 2,
                    "word": "smash",
                    "siblings": [
                        {"word": "repair"},
                        {"word": "restore"},
                        {"word": "polish"},
                    ],
                },
                {
                    "id": 3,
                    "word": "decline",
                    "siblings": [
                        {"word": "smash"},   # rejected: transitive-only for VBG intransitive slot
                        {"word": "improve"},
                        {"word": "recover"},
                        {"word": "advance"},
                    ],
                },
            ]
        }

    sk_vb = _make_skeleton(
        "sterilize",
        pos="verb",
        frame="... ____ the bottles with boiling water",
        quote="You must sterilize the bottles with boiling water.",
        anchor_type="object",
        options=["sterilize", "contaminate", "brush", "serialize"],
    )
    sk_vbn = _make_skeleton(
        "smashed",
        pos="verb",
        frame="... all windows had been ____",
        quote="All windows had been smashed.",
        options=["smashed", "serviced", "indicated", "trucked"],
    )
    sk_vbn["base_headword"] = "smash"
    sk_vbn["verb_form_tag"] = "VBN"

    sk_vbg = _make_skeleton(
        "declining",
        pos="verb",
        frame="... her health has been ____ progressively",
        quote="Her health has been declining progressively.",
        options=["declining", "increasing", "climbing", "lowering"],
    )
    sk_vbg["base_headword"] = "decline"
    sk_vbg["verb_form_tag"] = "VBG"

    # Object-control / passive-purpose stay skipped while v_obj_pp and prep verbs become hybrid-eligible
    sk_vobjpp = _make_skeleton("accuse", pos="verb", frame="... ____ [sb] of", anchor_type="v_obj_pp")
    sk_trust = _make_skeleton("trusted", pos="verb", frame="... ____ [someone] to [verb]")
    sk_comm = _make_skeleton("commercialized", pos="verb", frame="... will be ____ to [verb]")
    sk_beware = _make_skeleton("beware", pos="verb", frame="... ____ of dogs", anchor_type="prep")

    proposer = LexicalDistractorProposer(engine, llm_client=stub_llm)
    eligible = proposer._collect_eligible(
        [sk_vb, sk_vbn, sk_vbg, sk_vobjpp, sk_trust, sk_comm, sk_beware], "B2"
    )
    assert [(e["base_w"], e["transitivity"], e.get("syntax_mode"), e.get("syntax_prep")) for e in eligible] == [
        ("sterilize", "transitive", None, None),
        ("smash", "transitive", None, None),
        ("decline", "intransitive", None, None),
        ("accuse", "transitive", "v_obj_pp", "of"),
        ("beware", "intransitive", "prep", "of"),
    ]

    updated = proposer.propose_for_skeletons(
        [sk_vb, sk_vbn, sk_vbg, sk_trust, sk_comm],
        passage_level="B2",
        enabled=True,
    )
    assert updated == 3
    assert sk_vb["prescribed_options"] == ["sterilize", "contaminate", "infect", "corrupt"]
    assert sk_vbn["prescribed_options"] == ["smashed", "repaired", "restored", "polished"]
    assert sk_vbg["prescribed_options"] == ["declining", "improving", "recovering", "advancing"]
    assert all(m == "llm_verb_taxonomy" for m in sk_vbg["distractor_mechanisms"].values())
    assert sk_trust["prescribed_options"] == ["trusted", "refusal", "margin", "debt"]
    assert sk_comm["prescribed_options"] == ["commercialized", "refusal", "margin", "debt"]
    assert "llm_verb_taxonomy" in quiz_distractor_rerank._PROTECTED_MECHANISM_FRAGMENTS


def test_function_word_paradigms_include_given_and_alongside_without_synonyms():
    from librarian.linguistics import LinguisticEngine

    assert LinguisticEngine.is_function_word("given") is True
    assert LinguisticEngine.is_function_word("alongside") is True

    given_dists, _ = LinguisticEngine.get_function_word_distractors("given", target_count=3)
    assert len(given_dists) == 3
    assert "considering" not in given_dists

    alongside_dists, _ = LinguisticEngine.get_function_word_distractors("alongside", target_count=3)
    assert len(alongside_dists) == 3
    assert "beside" not in alongside_dists


def test_proposer_skips_indexed_preps_and_catches_unindexed_prep_safety_net():
    engine = _StubEngine()

    def stub_llm(_msgs):
        return {
            "items": [
                {
                    "id": 1,
                    "word": "pending",
                    "siblings": [
                        {"word": "ivory"},   # rejected: noun, not preposition/conjunction
                        {"word": "during"},
                        {"word": "until"},
                        {"word": "without"},
                    ],
                }
            ]
        }

    sk_despite = _make_skeleton("despite", pos="prep", frame="... ____ the rain")
    sk_given = _make_skeleton("given", pos="prep", frame="... ____ the budget")
    sk_alongside = _make_skeleton("alongside", pos="prep", frame="... ____ firefighters")
    sk_pending = _make_skeleton(
        "pending",
        pos="preposition",
        frame="... ____ formal approval",
        quote="Action is delayed pending formal approval.",
    )

    proposer = LexicalDistractorProposer(engine, llm_client=stub_llm)
    eligible = proposer._collect_eligible(
        [sk_despite, sk_given, sk_alongside, sk_pending], "B2"
    )
    assert [e["base_w"] for e in eligible] == ["pending"]

    updated = proposer.propose_for_skeletons(
        [sk_despite, sk_given, sk_alongside, sk_pending],
        passage_level="B2",
        enabled=True,
    )
    assert updated == 1
    assert sk_pending["prescribed_options"] == ["pending", "during", "until", "without"]
    assert all(m == "llm_func_taxonomy" for m in sk_pending["distractor_mechanisms"].values())
    # Indexed function words skipped untouched
    assert sk_despite["prescribed_options"] == ["despite", "refusal", "margin", "debt"]
    assert sk_given["prescribed_options"] == ["given", "refusal", "margin", "debt"]
    assert sk_alongside["prescribed_options"] == ["alongside", "refusal", "margin", "debt"]
    assert "llm_func_taxonomy" in quiz_distractor_rerank._PROTECTED_MECHANISM_FRAGMENTS


def test_proposer_deduplicates_mutually_synonymous_distractors():
    engine = _StubEngine()
    engine.ldoce_entries.update({
        "predictable": {"pos": "adjective", "pos_all": "adjective"},
        "anticipated": {"pos": "adjective", "pos_all": "adjective"},
        "routine": {"pos": "adjective", "pos_all": "adjective"},
        "deliberate": {"pos": "adjective", "pos_all": "adjective"},
        "because": {"pos": "conjunction", "pos_all": "conjunction"},
        "since": {"pos": "conjunction", "pos_all": "conjunction|preposition"},
        "unless": {"pos": "conjunction", "pos_all": "conjunction"},
        "although": {"pos": "conjunction", "pos_all": "conjunction"},
    })
    engine.synonyms.update({
        "predictable": {"anticipated"},
        "anticipated": {"predictable"},
    })
    engine._FUNCTION_WORD_SYNONYM_GROUPS = ({"because", "since"},)

    def stub_llm(_msgs):
        return {
            "items": [
                {
                    "id": 1,
                    "word": "unforeseen",
                    "siblings": [
                        {"word": "predictable"},
                        {"word": "anticipated"},
                        {"word": "routine"},
                        {"word": "deliberate"},
                    ],
                },
                {
                    "id": 2,
                    "word": "lest",
                    "siblings": [
                        {"word": "because"},
                        {"word": "since"},
                        {"word": "unless"},
                        {"word": "although"},
                    ],
                },
            ]
        }

    sk_adj = _make_skeleton(
        "unforeseen",
        pos="adj",
        frame="... some ____ emergency",
        quote="They planned for an unforeseen emergency.",
    )
    sk_conj = _make_skeleton(
        "lest",
        pos="conjunction",
        frame="... ____ [clause]",
        quote="Workers reinforced the levee lest floodwater enter.",
    )

    proposer = LexicalDistractorProposer(engine, llm_client=stub_llm)
    updated = proposer.propose_for_skeletons([sk_adj, sk_conj], passage_level="C1", enabled=True)
    assert updated == 2
    assert sk_adj["prescribed_options"] == ["unforeseen", "predictable", "routine", "deliberate"]
    assert sk_conj["prescribed_options"] == ["lest", "because", "unless", "although"]


def test_gate3_runs_after_proposer_so_rescued_items_survive_and_unrescued_drop():
    from collections import Counter
    from unittest.mock import patch
    from librarian.linguistics import LinguisticEngine as LE

    items = [
        {
            "word": "shelter",
            "part_of_speech": "noun",
            "definition": "a building where people without a home can stay for a short time",
            "quote": "Volunteers opened a temporary shelter after the flood.",
        },
        {
            "word": "refuge",
            "part_of_speech": "noun",
            "definition": "a place that gives protection from danger or bad weather",
            "quote": "Hikers sought a mountain refuge during the storm.",
        },
    ]

    # Force both skeletons to start with 3/3 corpus_fallback distractors so Gate 3 would have dropped them prematurely.
    def _fake_single(it, **_kwargs):
        w = it["word"]
        return {
            "target_word": w,
            "base_headword": w,
            "part_of_speech": "noun",
            "is_multi_word": False,
            "context_anchor": None,
            "anchor_type": "collocation",
            "anchor_downgrade": None,
            "cloze_slot_frame": "... a ____",
            "definition": it["definition"],
            "authentic_example": it["quote"],
            "prescribed_options": [w, "window", "pencil", "carpet"] if w == "shelter" else [w, "banana", "sofa", "curtain"],
            "distractor_mechanisms": (
                {"window": "corpus_fallback", "pencil": "corpus_fallback", "carpet": "corpus_fallback"}
                if w == "shelter"
                else {"banana": "corpus_fallback", "sofa": "corpus_fallback", "curtain": "corpus_fallback"}
            ),
            "micro_task": f"- Target Word: {w}\n- Required Stem Frame: ... a ____",
            "correct_answer_index": 0,
        }

    # Proposer rescues item 1 ('shelter') with valid noun siblings, while item 2 ('refuge') returns empty and remains fallback-heavy.
    def _fake_propose(self, eligible, **_kwargs):
        out = []
        for e in eligible:
            if e["base_w"] == "shelter":
                out.append({
                    "id": e["id"],
                    "siblings": [
                        {"word": "clinic"},
                        {"word": "hostel"},
                        {"word": "canteen"},
                    ],
                })
            else:
                out.append({"id": e["id"], "siblings": []})
        return {"items": out}

    def _safe_ldoce(word, *args, **kwargs):
        wl = str(word or "").strip().lower()
        if wl in {"shelter", "clinic", "hostel", "canteen"}:
            return {"word": wl, "kind": "article", "pos": "noun", "pos_all": ["noun"], "senses": [{"pos": "noun", "grammar": "[countable]"}]}
        return None

    with (
        patch.object(LE, "_build_single_item_skeleton", side_effect=_fake_single),
        patch.object(LE, "get_ldoce_entry", side_effect=_safe_ldoce),
        patch.object(LE, "is_cefr_compliant_distractor", return_value=True),
        patch.object(LE, "double_key_collision", return_value=(False, "")),
        patch.object(LE, "_rerank_semantic_distractors_via_llm", return_value=None),
        patch.object(LexicalDistractorProposer, "_call_llm", _fake_propose),
    ):
        skels = LE.build_precomputed_target_skeletons(
            items, target_count=2, passage_level="B2", enable_llm_rerank=True
        )

    assert [s["target_word"] for s in skels] == ["shelter"], skels
    assert set(skels[0]["prescribed_options"]) == {"shelter", "clinic", "hostel", "canteen"}
    assert all(m == "llm_noun_taxonomy" for m in skels[0]["distractor_mechanisms"].values())


def test_hybrid_prep_gerund_to_inf_referee_blending():
    from librarian.linguistics import LinguisticEngine as LE

    engine = _StubEngine()
    engine.ldoce_entries.update({
        "ignorant": {"pos": "adjective", "pos_all": "adjective", "senses": [{"pos": "adjective", "patterns": ["be ignorant of sth"]}]},
        "unconscious": {"pos": "adjective", "pos_all": "adjective", "senses": [{"pos": "adjective", "patterns": ["unconscious of sth"]}]},
        "blind": {"pos": "adjective", "pos_all": "adjective", "senses": [{"pos": "adjective", "patterns": ["blind to sth"]}]},
        "deaf": {"pos": "adjective", "pos_all": "adjective", "senses": [{"pos": "adjective", "patterns": ["deaf to sth"]}]},
        "agree": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[intransitive, transitive]"}]},
        "volunteer": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[intransitive, transitive]"}]},
        "avoid": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[transitive]"}]},
        "finish": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[transitive]"}]},
    })
    engine.get_cxn_banned_words = lambda groups: (
        {"avoid", "finish"} if "V_GERUND_ONLY" in (groups or []) else set()
    )

    def stub_llm(_msgs):
        return {
            "items": [
                {
                    "id": 1,
                    "word": "aware",
                    "siblings": [
                        {"word": "ignorant"},
                        {"word": "unconscious"},
                        {"word": "blind"},
                        {"word": "deaf"},
                    ],
                },
                {
                    "id": 2,
                    "word": "refuse",
                    "siblings": [
                        {"word": "agree"},
                        {"word": "volunteer"},
                        {"word": "avoid"},
                        {"word": "finish"},
                    ],
                },
            ]
        }

    sk_aware = _make_skeleton(
        "aware",
        pos="adj",
        frame="... are ____ of the danger",
        quote="The children are aware of the danger.",
        anchor_type="prep",
        mechanisms={"m": "preposition_valency"},
    )
    sk_aware["context_anchor"] = "of"
    sk_refuse = _make_skeleton(
        "refuse",
        pos="verb",
        frame="... ____ to do [sth]",
        quote="I absolutely refuse to take part.",
        anchor_type="to_inf",
        mechanisms={"m": "cxn_contrast"},
    )
    sk_refuse["context_anchor"] = "to_inf"

    proposer = LexicalDistractorProposer(engine, llm_client=stub_llm)
    updated = proposer.propose_for_skeletons([sk_aware, sk_refuse], passage_level="B2", enabled=True)
    assert updated == 2
    # Blended output prioritizes 1 sem_opp + up to 2 valency/cxn traps!
    assert sk_aware["prescribed_options"] == ["aware", "ignorant", "blind", "deaf"]
    assert sk_refuse["prescribed_options"] == ["refuse", "agree", "avoid", "finish"]

    # Device whitelist check: sense 0 (machine/tool) NOT allowed for N_SHELL_TO_DO; sense 4 (plan/trick) IS allowed (OALD 10).
    assert LE.is_cxn_subcat_allowed_for_sense("device", "N_SHELL_TO_DO", 0) is False
    assert LE.is_cxn_subcat_allowed_for_sense("device", "N_SHELL_TO_DO", 4) is True


def test_adj_position_inference_and_slot_sentence_alignment():
    engine = _StubEngine()
    engine.ldoce_entries.update({
        "afraid": {"pos": "adjective", "pos_all": "adjective"},
        "brave": {"pos": "adjective", "pos_all": "adjective"},
        "calm": {"pos": "adjective", "pos_all": "adjective"},
        "fearless": {"pos": "adjective", "pos_all": "adjective"},
        "worried": {"pos": "adjective", "pos_all": "adjective"},
        "cozy": {"pos": "adjective", "pos_all": "adjective"},
        "pleasant": {"pos": "adjective", "pos_all": "adjective"},
        "smooth": {"pos": "adjective", "pos_all": "adjective"},
        "comfortable": {"pos": "adjective", "pos_all": "adjective"},
    })
    for w in ("afraid", "brave", "calm", "fearless", "worried", "cozy", "pleasant", "smooth", "comfortable"):
        engine.cefr_map[w] = "B1"

    captured_payloads = []

    def stub_llm(messages):
        user_msg = messages[-1]["content"]
        items_block = user_msg.split("Items: ", 1)[1].split("\n\nReturn", 1)[0].strip()
        captured_payloads.extend(json.loads(items_block))
        return {
            "items": [
                {
                    "id": 1,
                    "word": "worried",
                    "siblings": [{"word": "afraid"}, {"word": "calm"}, {"word": "brave"}, {"word": "fearless"}],
                },
                {
                    "id": 2,
                    "word": "brave",
                    "siblings": [{"word": "afraid"}, {"word": "fearless"}, {"word": "calm"}, {"word": "worried"}],
                },
                {
                    "id": 3,
                    "word": "uncomfortable",
                    "siblings": [{"word": "afraid"}, {"word": "cozy"}, {"word": "pleasant"}, {"word": "smooth"}],
                },
            ]
        }

    # 1. Predicative slots followed by prepositions/clauses/adverbs -> "predicative", allowing `afraid`
    sk_prep = _make_skeleton(
        "worried",
        pos="adj",
        frame="... are ____ of the storm",
        quote="The villagers are worried of the storm.",
        anchor_type="collocation",
    )
    sk_comp = _make_skeleton(
        "brave",
        pos="adj",
        frame="... felt ____ than before",
        quote="She felt brave than before.",
        anchor_type="collocation",
    )
    # 2 & 3. Attributive frame with mismatched predicative quote -> aligns slot_sentence to frame & rejects `afraid`
    sk_mismatch = _make_skeleton(
        "uncomfortable",
        pos="adj",
        frame="... the ____ feeling",
        quote="Invariably the background was the same: dirt and poverty, and very uncomfortable.",
        anchor_type="modified_noun",
    )

    proposer = LexicalDistractorProposer(engine, llm_client=stub_llm)
    eligible = proposer._collect_eligible([sk_prep, sk_comp, sk_mismatch], passage_level="B1")
    assert [e["position"] for e in eligible] == ["predicative", "predicative", "attributive"]
    # Mismatched predicative quote replaced with attributive frame so LLM sees consistent slot_sentence
    assert eligible[2]["slot_sentence"] == "... the ____ feeling"

    # Also verify non-anchor predicative frames like "... is ____ enough" and "... are ____ with"
    assert proposer._infer_adj_position("collocation", "... is ____ enough") == "predicative"
    assert proposer._infer_adj_position("collocation", "... are ____ with") == "predicative"
    assert proposer._infer_adj_position("collocation", "... a glass of ____ water") == "attributive"

    proposer.propose_for_skeletons([sk_prep, sk_comp, sk_mismatch], passage_level="B1", enabled=True)
    assert [it["position"] for it in captured_payloads] == ["predicative", "predicative", "attributive"]
    # In predicative slot, `afraid` is allowed; in attributive slot, `afraid` is still blocked.
    assert "afraid" in sk_prep["prescribed_options"]
    assert "afraid" in sk_comp["prescribed_options"]
    assert "afraid" not in sk_mismatch["prescribed_options"]


def test_adj_frame_reconciles_anchor_type_and_prevents_split():
    from librarian.linguistics import LinguisticEngine as LE

    # 1. Pure unit tests on _reconcile_adj_anchor_with_frame (no pedlex required)
    assert LE._reconcile_adj_anchor_with_frame("... felt ____ at promoting", "animal", "modified_noun") == ("at", "prep")
    assert LE._reconcile_adj_anchor_with_frame("... a car is ____ to run", "car", "modified_noun") == ("to", "to_inf")
    assert LE._reconcile_adj_anchor_with_frame("... to work ____", "researcher", "modified_noun") == ("researcher", "verb_copula")
    assert LE._reconcile_adj_anchor_with_frame("... the ____ feeling", "be", "verb_copula") == ("feeling", "modified_noun")
    assert LE._reconcile_adj_anchor_with_frame("... remained ____ to man", "man", "modified_noun") == ("to", "prep")
    assert LE._reconcile_adj_anchor_with_frame("... remained ____ to his father", "to", "prep") == ("to", "prep")

    # Frame-first proposer checks even with contradictory anchor_type
    proposer = LexicalDistractorProposer(_StubEngine())
    assert proposer._infer_adj_position("modified_noun", "... felt ____ at promoting") == "predicative"
    assert proposer._infer_adj_position("modified_noun", "... a car is ____ to run") == "predicative"
    assert proposer._infer_adj_position("verb_copula", "... the ____ feeling") == "attributive"

    if not LE._ensure_ldoce_conn():
        return

    # 2. Live integration check on Lesson 41 cases: resentful & economical
    sk_res = LE.build_precomputed_target_skeletons([{
        "word": "resentful",
        "part_of_speech": "adj",
        "quote": "Apart from any moral considerations this is a stupid method of training, for it produces a resentful animal who at a later stage may well turn man-killer.",
    }], target_count=1)[0]
    assert sk_res.get("cloze_slot_frame") == "... is ____ about [something]"
    assert sk_res.get("anchor_type") == "prep"
    assert sk_res.get("context_anchor") == "about"

    eligible_res = proposer._collect_eligible([sk_res], passage_level="B2")
    if eligible_res:
        assert eligible_res[0]["position"] == "predicative"
        assert eligible_res[0]["slot_sentence"] == "... is ____ about [something]"

    sk_eco = LE.build_precomputed_target_skeletons([{
        "word": "economical",
        "part_of_speech": "adj",
        "quote": "The most economical age to capture an elephant for training is between fifteen and twenty years, for it is then almost ready to undertake heavy work and can begin to earn its keep straight away.",
    }], target_count=1)[0]
    assert sk_eco.get("cloze_slot_frame") == "... is ____ in [something]"
    assert sk_eco.get("anchor_type") == "prep"
    assert sk_eco.get("context_anchor") == "in"

    eligible_eco = proposer._collect_eligible([sk_eco], passage_level="B2")
    if eligible_eco:
        assert eligible_eco[0]["position"] == "predicative"


def test_one_item_per_line_collective_countability_slot_frame_and_teens_plural():
    """Verify one-item-per-line Items formatting, collective noun detection, slot_frame propagation, and plural teens alignment."""
    captured_prompts = []

    def stub_llm(messages):
        captured_prompts.append(messages[1]["content"])
        return {
            "items": [
                {
                    "id": 1,
                    "word": "staff",
                    "siblings": [
                        {"word": "board", "distinction": "governing group vs employees"},
                        {"word": "crew", "distinction": "operational team vs hospital staff"},
                        {"word": "committee", "distinction": "advisory body vs staff"},
                        {"word": "management", "distinction": "executives vs general staff"},
                    ],
                },
                {
                    "id": 2,
                    "word": "teens",
                    "siblings": [
                        {"word": "adult", "distinction": "older age group vs teens"},
                        {"word": "baby", "distinction": "infant vs teens"},
                        {"word": "ancestor", "distinction": "forebear vs teens"},
                        {"word": "child", "distinction": "younger child vs teens"},
                    ],
                },
            ]
        }

    engine = _StubEngine()
    for w in ("adult", "baby", "ancestor", "child", "board", "crew", "committee", "management"):
        engine.ldoce_entries[w] = {"pos": "noun", "pos_all": "noun"}
        engine.cefr_map[w] = "A2"
    engine.lemma_of = lambda w: "teen" if w == "teens" else w
    engine.is_morphological_plural_noun = lambda w: False  # Simulate teens returning False
    engine.can_pluralize_noun_distractor = lambda w: True
    engine.pluralize_noun = lambda w: {"adult": "adults", "baby": "babies", "ancestor": "ancestors", "child": "children"}.get(w, w + "s")

    sk_staff = _make_skeleton(
        "staff",
        pos="noun",
        frame="... been on the ____ of the hospital",
        quote="The staff wore hats all week.",
    )
    sk_staff["authentic_example"] = "My sister has been on the staff of the hospital for five years."
    sk_staff["definition"] = "[British English, especially British English] all the workers employed in an organization considered as a group"
    sk_teens = _make_skeleton(
        "teens",
        pos="noun",
        frame="... ____ to learn",
        quote="The teens at our community help me cut them out.",
    )
    sk_teens["definition"] = "a person who is between 13 and 19 years old"
    sk_teens["base_headword"] = "teen"

    engine.cefr_map["staff"] = "C2"  # Verify passage_level="A2" caps allowed_distractor_cefr to A1-B1
    proposer = LexicalDistractorProposer(engine, llm_client=stub_llm)
    eligible = proposer._collect_eligible([sk_staff, sk_teens], passage_level="A2")
    assert eligible[0]["countability"] == "collective"
    assert eligible[0]["allowed_distractor_cefr"] == "A1-B1"
    assert eligible[0]["sense_gloss"] == "all the workers employed in an organization considered as a group"
    assert eligible[0]["slot_sentence"] == "... been on the ____ of the hospital"
    assert eligible[1]["is_plural"] is True

    proposer.propose_for_skeletons([sk_staff, sk_teens], passage_level="A2", enabled=True)
    assert len(captured_prompts) == 1
    prompt_txt = captured_prompts[0]
    assert 'Items: [\n  {"id": 1,' in prompt_txt
    assert ',\n  {"id": 2,' in prompt_txt
    assert '"countability": "collective"' in prompt_txt
    assert '"slot_frame"' not in prompt_txt

    # teens pluralization applied to all singular sibling proposals
    teen_distractors = [o for o in sk_teens["prescribed_options"] if o != "teens"]
    assert set(teen_distractors) == {"adults", "babies", "ancestors"}


def test_build_slot_sentence_prefers_non_bare_frame_over_quote():
    build = LexicalDistractorProposer._build_slot_sentence
    # Non-bare Required Stem Frame wins over a mismatched dictionary example
    assert (
        build("join", "... ____ [something] and [something]", "Join one section of pipe to the next.", "join")
        == "... ____ [something] and [something]"
    )
    assert (
        build("freedom", "... ____ to [verb]", "I was enjoying the freedom of not having to go to work.", "freedom")
        == "... ____ to [verb]"
    )
    assert (
        build("voices", "... a babble of ____", "The patient said that he heard voices in his head.", "voice")
        == "... a babble of ____"
    )
    # Bare / empty Free-LLM slot falls back to masked quote
    assert (
        build("stranger", "... ____ ...", "He was tired of being accosted by strangers in the street.", "stranger")
        == "He was tired of being accosted by ____ in the street."
    )
    assert (
        build("stranger", "", "He was tired of being accosted by stranger in the street.", "stranger")
        == "He was tired of being accosted by ____ in the street."
    )


def test_filter_candidates_deduplicates_oald_synonym_group_siblings():
    """Synonymous antonym clusters (common/typical/average) must deduplicate via OALD synonym_groups."""
    from collections import Counter

    stub = _StubEngine()
    stub.ldoce_entries.update({
        w: {"pos": "adjective", "pos_all": "adjective"}
        for w in ("unparalleled", "common", "typical", "average", "fragile", "brief")
    })
    stub.get_ldoce_thesaurus = lambda w, pos=None: (
        [{"word": "typical"}, {"word": "average"}] if w == "common" else []
    )
    proposer = LexicalDistractorProposer(stub)
    entry = {
        "pos": "adj",
        "base_w": "unparalleled",
        "target_word": "unparalleled",
        "is_plural": False,
        "anchor": "collection",
        "anchor_type": "modified_noun",
        "quote": "The museum houses an unparalleled collection of art.",
        "frame": "... an ____ collection",
        "cefr": "C1",
        "position": "attributive",
        "syntax_mode": None,
        "syntax_prep": None,
    }
    survivors = proposer._filter_candidates(
        ["common", "typical", "average", "fragile", "brief"],
        entry,
        banned=set(),
        batch_used=Counter(),
        passage_level="C1",
    )
    assert survivors == ["common", "fragile", "brief"], survivors


def test_role_based_unified_one_plus_two_pure_semantic_and_antonym_recalibration():
    """Pure semantic slots preserve LLM best-to-weakest ranking without capping 'opposite'
    (allowing strongly polar words to take 3 opposites instead of padding with same-polarity peers)."""
    from collections import Counter

    stub = _StubEngine()
    stub.ldoce_entries.update({
        w: {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "grammar": "[transitive]"}]}
        for w in ("grab", "release", "drop", "lose", "avoid", "ignore")
    })
    stub.get_antonyms = lambda w, pos=None: {"release", "drop"} if w == "grab" else set()
    proposer = LexicalDistractorProposer(stub)
    entry = {
        "pos": "verb",
        "base_w": "grab",
        "target_word": "grab",
        "verb_form_tag": "VB",
        "is_plural": False,
        "anchor": "hold",
        "anchor_type": "object",
        "quote": "She grabbed hold of his arm.",
        "frame": "... ____ [someone/something]",
        "cefr": "B1",
        "transitivity": "transitive",
        "syntax_mode": None,
        "syntax_prep": None,
    }
    survivors = proposer._filter_candidates(
        [
            {"word": "release", "role": "opposite"},
            {"word": "drop", "role": "orthogonal"},  # mis-tagged; recalibrated to 'opposite' via get_antonyms!
            {"word": "lose", "role": "opposite"},
            {"word": "avoid", "role": "orthogonal"},
            {"word": "ignore", "role": "orthogonal"},
        ],
        entry,
        banned=set(),
        batch_used=Counter(),
        passage_level="B1",
    )
    assert survivors == ["release", "drop", "lose"], survivors


def test_prep_mode_allows_near_synonym_valency_traps_and_preserves_symbolic_traps():
    """In syntax_mode='prep', near-synonyms that do NOT take the anchor prep become verified valency_trap,
    same-prep synonyms stay blocked, and symbolic_valency_traps survive when LLM returns zero traps."""
    from collections import Counter

    stub = _StubEngine()
    stub.ldoce_entries.update({
        "gaze": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "patterns": ["gaze at sb/sth"]}]},
        "stare": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "patterns": ["stare at sb/sth"]}]},
        "glare": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "patterns": ["glare at sb/sth"]}]},
        "watch": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "patterns": ["watch sb/sth"]}]},
        "observe": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "patterns": ["observe sb/sth"]}]},
        "notice": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "patterns": ["notice sb/sth"]}]},
        "ignore": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "patterns": ["ignore sb/sth"]}]},
        "blink": {"pos": "verb", "pos_all": "verb", "senses": [{"pos": "verb", "patterns": ["blink at sb/sth"]}]},
    })
    stub.synonyms.update({
        "gaze": {"stare", "watch", "observe"},
        "stare": {"gaze"},
        "watch": {"gaze"},
        "observe": {"gaze"},
    })

    proposer = LexicalDistractorProposer(stub)
    entry = {
        "pos": "verb",
        "base_w": "gaze",
        "target_word": "gaze",
        "verb_form_tag": "VB",
        "is_plural": False,
        "anchor": "at",
        "anchor_type": "prep",
        "quote": "She gazed at him in amazement.",
        "frame": "... ____ at",
        "cefr": "B2",
        "transitivity": "intransitive",
        "syntax_mode": "prep",
        "syntax_prep": "at",
        "symbolic_valency_traps": [],
    }
    survivors = proposer._filter_candidates(
        [
            {"word": "stare", "role": "valency_trap"},  # takes 'at' -> blocked synonym double-key
            {"word": "glare", "role": "opposite"},
            {"word": "blink", "role": "orthogonal"},
            {"word": "watch", "role": "valency_trap"},  # near-synonym NOT taking 'at' -> kept!
            {"word": "observe", "role": "valency_trap"},
        ],
        entry,
        banned=set(),
        batch_used=Counter(),
        passage_level="B2",
    )
    assert "stare" not in survivors, survivors
    assert survivors == ["glare", "watch", "observe"], survivors

    entry_fb = dict(entry, symbolic_valency_traps=["ignore", "notice"])
    survivors_fb = proposer._filter_candidates(
        [{"word": "glare", "role": "opposite"}, {"word": "blink", "role": "orthogonal"}],
        entry_fb,
        banned=set(),
        batch_used=Counter(),
        passage_level="B2",
    )
    assert survivors_fb == ["glare", "ignore", "notice"], survivors_fb


def test_negated_slot_appends_polarity_warning_in_syntax_note():
    captured_payloads = []

    def stub_llm(messages):
        user_msg = messages[-1]["content"]
        items_block = user_msg.split("Items: ", 1)[1].split("\n\nReturn", 1)[0].strip()
        captured_payloads.extend(json.loads(items_block))
        return {"items": []}

    stub = _StubEngine()
    proposer = LexicalDistractorProposer(stub, llm_client=stub_llm)
    proposer._call_llm([
        {
            "id": 1,
            "base_w": "abide",
            "pos": "verb",
            "cefr": "C2",
            "allowed_distractor_cefr": "B2-C2",
            "transitivity": "transitive",
            "sense_gloss": "to dislike somebody/something so much",
            "slot_sentence": "I could not ____ people with no sense of humour.",
            "syntax_mode": None,
            "syntax_prep": None,
        }
    ])
    assert len(captured_payloads) == 1
    assert "directly negated" in captured_payloads[0].get("syntax_note", "").lower()


def test_appositive_of_noun_slot_is_proposer_eligible_while_true_partitive_stays_protected():
    """'crime of ____' (burglary) must enter LexicalDistractorProposer; true partitive 'a ____ of cake' stays skipped."""
    stub = _StubEngine()
    proposer = LexicalDistractorProposer(stub)

    sk_burglary = _make_skeleton(
        "burglary",
        pos="noun",
        frame="... crime of ____",
        quote="She committed the crime of burglary.",
        anchor_type="partitive",
    )
    sk_burglary["context_anchor"] = "crime of"

    sk_piece = _make_skeleton(
        "piece",
        pos="noun",
        frame="... a ____ of cake",
        quote="He ate a piece of cake.",
        anchor_type="partitive",
    )
    sk_piece["context_anchor"] = "cake"

    eligible = proposer._collect_eligible([sk_burglary, sk_piece], "B1")
    assert [e["base_w"] for e in eligible] == ["burglary"], eligible


def test_noun_to_inf_frame_passes_to_inf_anchor_to_double_key_collision():
    """Noun '____ to [verb]' frames must pass anchor='to_inf', anchor_type='to_inf' to double_key_collision."""
    from collections import Counter

    stub = _StubEngine()
    stub.ldoce_entries.update({
        w: {"pos": "noun", "pos_all": "noun"}
        for w in ("failure", "refusal", "hesitation", "tendency")
    })
    stub._is_primarily_uncountable_noun = lambda w: w in ("failure", "refusal", "hesitation", "tendency")
    stub._is_primarily_countable_noun = lambda w: False
    dk_calls = []

    def spy_dk(target, cand, anchor, anchor_type, pos=None, quote=None, definition=None):
        dk_calls.append((target, cand, anchor, anchor_type, pos))
        if target == "failure" and cand == "refusal" and anchor_type == "to_inf":
            return True, "double_key_pattern"
        return False, "none"

    stub.double_key_collision = spy_dk
    proposer = LexicalDistractorProposer(stub)
    entry = {
        "pos": "noun",
        "base_w": "failure",
        "target_word": "failure",
        "is_plural": False,
        "countability": "uncountable",
        "anchor": "to",
        "anchor_type": "collocation",
        "quote": "The witness faced perjury charges for his failure to disclose the assets.",
        "frame": "... ____ to [verb]",
        "cefr": "B2",
        "syntax_mode": None,
        "syntax_prep": None,
    }
    survivors = proposer._filter_candidates(
        [
            {"word": "refusal", "role": "opposite"},
            {"word": "hesitation", "role": "orthogonal"},
            {"word": "tendency", "role": "orthogonal"},
        ],
        entry,
        banned=set(),
        batch_used=Counter(),
        passage_level="B2",
    )
    assert "refusal" not in survivors, survivors
    assert dk_calls, "Expected double_key_collision to be called"
    assert "refusal" in (entry.get("_rejected_dk") or set())
    assert all(c[2] == "to_inf" and c[3] == "to_inf" for c in dk_calls), dk_calls

    sk_fail = _make_skeleton(
        "failure",
        pos="noun",
        frame="... ____ to [verb]",
        options=["failure", "refusal", "attempt", "struggle"],
    )
    LexicalDistractorProposer._apply_survivors(
        sk_fail, "failure", "noun", survivors, Counter(), rejected_dk=entry.get("_rejected_dk")
    )
    assert "refusal" not in sk_fail["prescribed_options"], sk_fail["prescribed_options"]


def test_one_hop_synonym_overlap_blocks_near_double_key_orthogonal():
    """1-hop synonym overlap (perspective <-> opinion via 'view') blocks 'orthogonal' near-synonyms,
    while allowing safe peers ('evidence') and never blocking explicit 'opposite' or verified valency_traps."""
    from collections import Counter

    stub = _StubEngine()
    stub.ldoce_entries.update({
        w: {"pos": "noun", "pos_all": "noun"}
        for w in ("perspective", "opinion", "evidence", "blindness")
    })
    stub.get_ldoce_thesaurus = lambda w, pos=None: (
        [{"word": "view"}] if w in ("perspective", "opinion") else []
    )
    proposer = LexicalDistractorProposer(stub)
    entry = {
        "pos": "noun",
        "base_w": "perspective",
        "target_word": "perspective",
        "is_plural": False,
        "countability": "countable",
        "anchor": "on",
        "anchor_type": "collocation",
        "quote": "A historical perspective may help us understand the issue.",
        "frame": "... ____ on [something]",
        "cefr": "B2",
        "syntax_mode": None,
        "syntax_prep": None,
    }
    survivors = proposer._filter_candidates(
        [
            {"word": "blindness", "role": "opposite"},
            {"word": "opinion", "role": "orthogonal"},  # shares 'view' -> blocked!
            {"word": "evidence", "role": "orthogonal"},
        ],
        entry,
        banned=set(),
        batch_used=Counter(),
        passage_level="B2",
    )
    assert "opinion" not in survivors, survivors
    assert survivors == ["blindness", "evidence"], survivors


def test_oxbridge_failure_blocks_refusal_using_frame_not_passage_quote():
    """Even when the passage quote separates 'failure' and 'to' ('failure of state schools to achieve'),
    Stage-2 double_key_collision must screen against the actual frame ('... failure to [verb]') and block 'refusal'."""
    from collections import Counter
    from unittest.mock import patch
    from librarian.linguistics import LinguisticEngine as LE

    item = {
        "word": "failure",
        "pos": "noun",
        "definition": "an act of not doing something, especially something that you are expected to do",
        "quote": (
            "After all, parents cannot be blamed for wanting the best education for their children "
            "and Oxbridge cannot be held responsible for the failure of state schools to achieve the necessary grades."
        ),
    }

    def _fake_call(self, eligible):
        return {
            "items": [
                {
                    "id": e["id"],
                    "siblings": [
                        {"word": "refusal", "role": "opposite"},
                        {"word": "readiness", "role": "opposite"},
                        {"word": "hesitation", "role": "orthogonal"},
                        {"word": "struggle", "role": "orthogonal"},
                    ],
                }
                for e in eligible
            ]
        }

    with patch.object(LexicalDistractorProposer, "_call_llm", _fake_call):
        sks = LE.build_precomputed_target_skeletons([item], enable_llm_rerank=True)

    assert len(sks) == 1
    opts = [o.lower() for o in (sks[0].get("prescribed_options") or [])]
    assert sks[0].get("cloze_slot_frame") == "... ____ to [verb]", sks[0].get("cloze_slot_frame")
    assert "refusal" not in opts, opts
    assert "readiness" not in opts, opts


def test_proposer_observability_llm_error_invalid_and_partial_degradation(caplog):
    import logging

    def _make_sk(word: str, defn: str, quote: str) -> dict:
        return {
            "target_word": word,
            "base_headword": word,
            "part_of_speech": "noun",
            "definition": defn,
            "candidate_quote": quote,
            "cloze_slot_frame": f"... the ____ of the project",
            "prescribed_options": [word, "alpha", "beta", "gamma"],
            "correct_answer_index": 0,
            "distractor_mechanisms": {"alpha": "symbolic", "beta": "symbolic", "gamma": "symbolic"},
            "micro_task": f"- Prescribed Options: [{word}, alpha, beta, gamma]",
        }

    engine = _StubEngine()
    for w in ("budget", "cost", "profit", "risk", "delay", "shortage", "failure", "growth", "safety"):
        engine.ldoce_entries[w] = {"pos": "noun", "pos_all": "noun"}

    # 1. llm_error
    def _boom(_eligible):
        raise TimeoutError("simulated timeout")

    sk1 = _make_sk("budget", "a financial plan", "The budget was approved.")
    p_err = LexicalDistractorProposer(engine, llm_client=_boom)
    with caplog.at_level(logging.WARNING):
        assert p_err.propose_for_skeletons([sk1], passage_level="B1", enabled=True) == 0
    assert p_err.last_stats["status"] == "llm_error"
    assert p_err.last_stats["fallback_words"] == ["budget"]
    assert "simulated timeout" in p_err.last_stats["error"]
    assert sk1["distractor_proposer_status"] == "symbolic_fallback"
    assert any("llm_error" in r.message for r in caplog.records)

    # 2. invalid_response
    caplog.clear()
    sk2 = _make_sk("budget", "a financial plan", "The budget was approved.")
    p_inv = LexicalDistractorProposer(engine, llm_client=lambda _e: [])
    with caplog.at_level(logging.WARNING):
        assert p_inv.propose_for_skeletons([sk2], passage_level="B1", enabled=True) == 0
    assert p_inv.last_stats["status"] == "invalid_response"
    assert p_inv.last_stats["fallback_words"] == ["budget"]
    assert sk2["distractor_proposer_status"] == "symbolic_fallback"
    assert any("invalid_response" in r.message for r in caplog.records)

    # 3. degraded: 1 llm_full (3 survivors), 1 llm_partial (1 survivor), 1 symbolic_fallback (0 survivors)
    caplog.clear()
    sk_full = _make_sk("budget", "a financial plan", "The budget was approved.")
    sk_part = _make_sk("growth", "an increase in size", "The growth was steady.")
    sk_none = _make_sk("safety", "being protected from danger", "The safety was assured.")

    def _mixed(_eligible):
        return {
            "items": [
                {
                    "id": 1,
                    "siblings": [
                        {"word": "cost", "role": "opposite"},
                        {"word": "profit", "role": "opposite"},
                        {"word": "risk", "role": "orthogonal"},
                    ],
                },
                {
                    "id": 2,
                    "siblings": [
                        {"word": "delay", "role": "orthogonal"},
                    ],
                },
                {
                    "id": 3,
                    "siblings": [],
                },
            ]
        }

    p_mix = LexicalDistractorProposer(engine, llm_client=_mixed)
    with caplog.at_level(logging.WARNING):
        updated = p_mix.propose_for_skeletons([sk_full, sk_part, sk_none], passage_level="B1", enabled=True)
    assert updated == 2
    assert p_mix.last_stats["status"] == "degraded"
    assert p_mix.last_stats["eligible_count"] == 3
    assert p_mix.last_stats["full_llm_count"] == 1
    assert p_mix.last_stats["partial_fallback_words"] == ["growth"]
    assert p_mix.last_stats["fallback_words"] == ["safety"]
    assert sk_full["distractor_proposer_status"] == "llm_full"
    assert sk_part["distractor_proposer_status"] == "llm_partial"
    assert sk_none["distractor_proposer_status"] == "symbolic_fallback"
    assert any("degraded" in r.message for r in caplog.records)


def test_unverified_valency_trap_rejected_on_prep_slot():
    """LLM-declared 'valency_trap' that actually takes the slot preposition (e.g. 'associate' + 'with') must be rejected."""
    from librarian.linguistics import LinguisticEngine as LE

    if not LE._ensure_ldoce_conn():
        return

    sk = {
        "target_word": "interlinked",
        "base_headword": "interlink",
        "part_of_speech": "verb",
        "verb_form_tag": "VBN",
        "context_anchor": "with",
        "anchor_type": "prep",
        "definition": "to connect things; to be connected with other things",
        "candidate_quote": "The systems are interlinked with each other.",
        "cloze_slot_frame": "... is ____ with [something]",
        "prescribed_options": ["interlinked", "disconnected", "detached", "separated"],
        "correct_answer_index": 0,
        "distractor_mechanisms": {"disconnected": "symbolic", "detached": "symbolic", "separated": "symbolic"},
        "micro_task": "- Prescribed Options: [interlinked, disconnected, detached, separated]",
    }

    def _fake_llm(_eligible):
        return {
            "items": [
                {
                    "id": 1,
                    "siblings": [
                        {"word": "disconnect", "role": "opposite"},
                        {"word": "detach", "role": "opposite"},
                        {"word": "associate", "role": "valency_trap"},
                        {"word": "relate", "role": "valency_trap"},
                        {"word": "integrate", "role": "valency_trap"},
                    ],
                }
            ]
        }

    proposer = LexicalDistractorProposer(LE, llm_client=_fake_llm)
    updated = proposer.propose_for_skeletons([sk], passage_level="C1", enabled=True)
    assert updated == 1
    opts = [o.lower() for o in sk["prescribed_options"]]
    assert "associated" not in opts, opts
    assert "associate" not in opts, opts
    assert "integrated" not in opts, opts  # PedLex attests 'integrate ... with'
    assert "disconnected" in opts, opts
    assert "detached" in opts, opts
    assert "related" in opts, opts  # PedLex attests 'relate ... to' (not 'with')


def test_get_synonyms_pos_filtering_prevents_cross_pos_pollution():
    from librarian.linguistics import LinguisticEngine as LE

    noun_syns = LE.get_synonyms("control", pos="noun")
    all_syns = LE.get_synonyms("control")
    assert len(noun_syns) < len(all_syns)
    assert "determine" not in noun_syns
    assert "lead" not in noun_syns


def test_noun_to_inf_and_prep_slots_emit_syntax_note_and_a2_requests_10_candidates():
    from librarian.linguistics import LinguisticEngine as LE

    captured = []

    def _capture_llm(messages):
        captured.append(messages[1]["content"])
        return {"items": []}

    sks = [
        {
            "target_word": "control",
            "base_headword": "control",
            "part_of_speech": "noun",
            "definition": "the ability to make somebody/something do what you want",
            "cloze_slot_frame": "... ____ over [someone/something]",
            "prescribed_options": ["control", "screen", "information", "equipment"],
            "correct_answer_index": 0,
            "distractor_mechanisms": {},
        },
        {
            "target_word": "freedom",
            "base_headword": "freedom",
            "part_of_speech": "noun",
            "definition": "the power or right to do or say what you want without anyone stopping you",
            "cloze_slot_frame": "... ____ to [verb]",
            "prescribed_options": ["freedom", "support", "check", "circle"],
            "correct_answer_index": 0,
            "distractor_mechanisms": {},
        },
    ]
    proposer = LexicalDistractorProposer(LE, llm_client=_capture_llm)
    eligible = proposer._collect_eligible(sks, passage_level="A2")
    by_w = {e["base_w"]: e for e in eligible}
    assert by_w["control"]["syntax_mode"] == "prep"
    assert by_w["control"]["syntax_prep"] == "over"
    assert by_w["freedom"]["syntax_mode"] == "noun_to_inf"
    proposer._call_llm(eligible, passage_level="A2")
    assert captured
    prompt = captured[0]
    assert "Passage Level: CEFR A2 | Allowed Distractor Band: A1-B1" in prompt
    assert "up to 8 (aim for 6-8) single-word British English distractors" in prompt
    items_block = prompt.split("Items: ", 1)[1].split("\n\nReturn", 1)[0].strip()
    payload = json.loads(items_block)
    assert all("cefr" not in it and "allowed_distractor_cefr" not in it for it in payload)
    assert all("syntax_note" not in it for it in payload)


def test_polysemous_1hop_dual_bridge_allows_voice_vs_song():
    from collections import Counter
    from librarian.linguistics import LinguisticEngine as LE

    sk_voice = {
        "target_word": "voices",
        "base_headword": "voice",
        "part_of_speech": "noun",
        "definition": "the sound or sounds produced through the mouth by a person speaking or singing",
        "cloze_slot_frame": "... a babble of ____",
        "prescribed_options": ["voices", "shouts", "laughs", "rocks"],
        "correct_answer_index": 0,
        "distractor_mechanisms": {},
    }
    proposer = LexicalDistractorProposer(LE)
    eligible = proposer._collect_eligible([sk_voice], passage_level="A2")
    survivors = proposer._filter_candidates(
        raw_siblings=[
            {"word": "song", "role": "orthogonal"},
            {"word": "shout", "role": "orthogonal"},
            {"word": "laugh", "role": "orthogonal"},
        ],
        entry=eligible[0],
        banned=set(),
        batch_used=Counter(),
        passage_level="A2",
    )
    assert "songs" in {s.lower() for s in survivors}, survivors


def test_proposer_chunks_large_batches_by_max_batch_size():
    engine = _StubEngine()
    chunk_sizes = []

    def stub_llm(messages):
        user_msg = messages[-1]["content"]
        items_block = user_msg.split("Items: ", 1)[1].split("\n\nReturn", 1)[0].strip()
        items = json.loads(items_block)
        chunk_sizes.append(len(items))
        return {
            "items": [
                {
                    "id": it["id"],
                    "word": it["word"],
                    "siblings": [
                        {"word": "clinic", "role": "orthogonal"},
                        {"word": "hostel", "role": "orthogonal"},
                        {"word": "canteen", "role": "orthogonal"},
                    ],
                }
                for it in items
            ]
        }

    sks = [
        _make_skeleton(f"shelter", pos="noun", frame="... a ____", quote="A shelter.")
        for _ in range(12)
    ]
    for w in ("shelter", "clinic", "hostel", "canteen"):
        engine.ldoce_entries[w] = {"pos": "noun", "pos_all": "noun", "senses": [{"pos": "noun", "grammar": "[countable]"}]}
        engine.cefr_map[w] = "B1"

    proposer = LexicalDistractorProposer(engine, llm_client=stub_llm)
    proposer.propose_for_skeletons(sks, passage_level="B2", enabled=True)
    assert chunk_sizes == [10, 2], chunk_sizes


def test_proposer_salvages_complete_items_from_truncated_json():
    truncated = (
        '{\n'
        '  "items": [\n'
        '    {"id": 8, "word": "outrageous", "siblings": [\n'
        '      {"word": "acceptable", "role": "opposite"},\n'
        '      {"word": "reasonable", "role": "opposite"},\n'
        '      {"word": "polite", "role": "opposite"}\n'
        '    ]},\n'
        '    {"id": 10, "word": "closely", "siblings": [\n'
        '      {"word": "directly", "role": "orthogonal", "distinction": '
    )
    parsed = LexicalDistractorProposer._parse_or_salvage_json(truncated)
    assert [it["id"] for it in parsed["items"]] == [8]
    assert [s["word"] for s in parsed["items"][0]["siblings"]] == [
        "acceptable", "reasonable", "polite"
    ]


def test_symbolic_antonym_fastpath_skips_llm_when_three_mutual_exclusions_exist():
    from librarian.linguistics import LinguisticEngine as LE

    calls = 0

    def stub_llm(_msgs):
        nonlocal calls
        calls += 1
        return {
            "items": [
                {
                    "id": 1,
                    "word": "outrageous",
                    "siblings": [
                        {"word": "predictable", "role": "orthogonal"},
                        {"word": "ordinary", "role": "orthogonal"},
                    ],
                }
            ]
        }

    sk = _make_skeleton(
        "outrageous",
        pos="adj",
        frame="... an ____ decision",
        quote="It was an outrageous decision.",
        definition="very shocking and unacceptable",
    )
    proposer = LexicalDistractorProposer(LE, llm_client=stub_llm)
    updated = proposer.propose_for_skeletons([sk], passage_level="B2", enabled=True)
    assert updated == 1
    assert calls == 1
    assert proposer.last_stats["symbolic_fastpath_count"] == 0
    assert sk["distractor_proposer_status"] == "llm_full"
    assert sk["prescribed_options"][0] == "outrageous"
    assert len(sk["prescribed_options"]) == 4
    mechs = list(sk["distractor_mechanisms"].values())
    assert mechs.count("symbolic_antonym") == 1
    assert mechs.count("llm_adj_taxonomy") == 2


def test_symbolic_antonym_hybrid_lock_fills_remaining_slot_with_llm():
    from librarian.linguistics import LinguisticEngine as LE

    calls = 0

    def stub_llm(_msgs):
        nonlocal calls
        calls += 1
        return {
            "items": [
                {
                    "id": 1,
                    "word": "boon",
                    "siblings": [
                        {"word": "asset", "role": "orthogonal"},
                        {"word": "nuisance", "role": "opposite"},
                        {"word": "liability", "role": "opposite"},
                        {"word": "delay", "role": "orthogonal"},
                    ],
                }
            ]
        }

    sk = _make_skeleton(
        "boon",
        pos="noun",
        frame="... a real ____",
        quote="The new bridge was a real boon.",
        definition="something that is very helpful and makes life easier for you",
    )
    proposer = LexicalDistractorProposer(LE, llm_client=stub_llm)
    updated = proposer.propose_for_skeletons([sk], passage_level="C1", enabled=True)
    assert updated == 1
    assert calls == 1
    assert proposer.last_stats["symbolic_fastpath_count"] == 0
    assert sk["distractor_proposer_status"] == "llm_full"
    assert sk["prescribed_options"][0] == "boon"
    assert sk["prescribed_options"][1] == "curse"
    assert sk["distractor_mechanisms"]["curse"] == "symbolic_antonym"
    other_mechs = [m for w, m in sk["distractor_mechanisms"].items() if w != "curse"]
    assert other_mechs == ["llm_noun_taxonomy", "llm_noun_taxonomy"]


def test_symbolic_antonym_fastpath_does_not_bypass_branch_a_valency_slots():
    from collections import Counter
    from librarian.linguistics import LinguisticEngine as LE

    sk = _make_skeleton(
        "aware",
        pos="adj",
        frame="... ____ of [noun]",
        quote="She was aware of the risk.",
        definition="knowing or realizing something",
    )
    sk["anchor_type"] = "prep"
    sk["context_anchor"] = "of"
    proposer = LexicalDistractorProposer(LE)
    entry = proposer._collect_eligible([sk], "B2")[0]
    assert entry.get("syntax_mode") == "prep"
    assert proposer._collect_symbolic_antonym_seeds(entry, set(), Counter(), "B2") == []


def test_platinum_synform_candidates_recall_and_negative_bounds():
    from librarian.linguistics import LinguisticEngine as LE

    assert "adopt" in LE.get_platinum_synform_candidates("adapt", pos="verb", passage_level="B2", limit=3)
    assert "principle" in LE.get_platinum_synform_candidates("principal", pos="noun", passage_level="B2", limit=3)
    assert "discrete" in LE.get_platinum_synform_candidates("discreet", pos="adj", passage_level="C1", limit=3)
    assert "edition" in LE.get_platinum_synform_candidates("addition", pos="noun", passage_level="B1", limit=3)

    # Negative bounds: never pull noisy raw-spelling paronyms or trivial prefix-drop substrings
    boon_syn = LE.get_platinum_synform_candidates("boon", pos="noun", passage_level="C1", limit=3)
    assert "goon" not in boon_syn and "noon" not in boon_syn, boon_syn

    out_syn = LE.get_platinum_synform_candidates("outrageous", pos="adj", passage_level="B2", limit=3)
    assert "courageous" not in out_syn, out_syn

    addr_syn = LE.get_platinum_synform_candidates("address", pos="verb", passage_level="B2", limit=3)
    assert "dress" not in addr_syn, addr_syn


def test_branch_b_synform_and_antonym_hybrid_lock_adapt():
    from librarian.linguistics import LinguisticEngine as LE

    calls = 0

    def stub_llm(_msgs):
        nonlocal calls
        calls += 1
        return {
            "items": [
                {
                    "id": 1,
                    "word": "adapt",
                    "siblings": [
                        {"word": "ignore", "role": "orthogonal"},
                        {"word": "reject", "role": "opposite"},
                        {"word": "abandon", "role": "opposite"},
                    ],
                }
            ]
        }

    sk = _make_skeleton(
        "adapt",
        pos="verb",
        frame="... to ____ your approach",
        quote="You need to adapt your approach to local customs.",
        definition="to change your behaviour in order to deal more successfully with a new situation",
    )
    proposer = LexicalDistractorProposer(LE, llm_client=stub_llm)
    updated = proposer.propose_for_skeletons([sk], passage_level="B2", enabled=True)
    assert updated == 1
    assert "adopt" in sk["prescribed_options"]
    assert sk["distractor_mechanisms"]["adopt"] == "symbolic_synform"
    assert sk["prescribed_options"][0] == "adapt"
    assert len(sk["prescribed_options"]) == 4


def test_branch_b_transitive_verb_vi_only_valency_trap():
    from collections import Counter
    from librarian.linguistics import LinguisticEngine as LE

    proposer = LexicalDistractorProposer(LE)

    # Active direct-object past-tense slot -> inflected pure vi-only valency traps
    sk_active = _make_skeleton(
        "advanced",
        pos="verb",
        frame="... ____ the plan",
        quote="The team advanced the plan ahead of schedule.",
        definition="to help something to succeed",
    )
    sk_active["base_headword"] = "advance"
    entry_active = proposer._collect_eligible([sk_active], "B2")[0]
    seeds, mech_map = proposer._collect_symbolic_branch_b_seeds(
        entry_active, set(), Counter(), "B2"
    )
    vi_hits = [s for s in seeds if mech_map.get(s.lower()) == "symbolic_vi_trap"]
    assert vi_hits, (seeds, mech_map)
    assert any(h.endswith("ed") for h in vi_hits), vi_hits

    # Passive frame -> must NOT emit vi-only valency traps
    sk_passive = _make_skeleton(
        "advanced",
        pos="verb",
        frame="... was ____ yesterday",
        quote="The plan was advanced yesterday.",
        definition="to help something to succeed",
    )
    sk_passive["base_headword"] = "advance"
    entry_passive = proposer._collect_eligible([sk_passive], "B2")[0]
    _, passive_mechs = proposer._collect_symbolic_branch_b_seeds(
        entry_passive, set(), Counter(), "B2"
    )
    assert "symbolic_vi_trap" not in passive_mechs.values(), passive_mechs


def test_proposer_includes_half_slice_adj_modifier_and_legacy_noun_mechanisms():
    from librarian.linguistics import LinguisticEngine as LE

    proposer = LexicalDistractorProposer(LE)

    sk_dividing = _make_skeleton(
        "dividing",
        pos="set phrase",
        frame="... ____ line",
        quote="The river was chosen as a dividing line between the two districts.",
        definition="a place that separates two areas",
        options=["dividing", "worry", "checkout", "direct"],
        mechanisms={
            "worry": "half_slice_compound_noun_modifier",
            "checkout": "half_slice_compound_noun_modifier",
            "direct": "half_slice_compound_noun_modifier",
        },
    )
    sk_dividing["base_headword"] = "dividing line"

    sk_tax = _make_skeleton(
        "habitat",
        pos="noun",
        frame="... natural ____",
        quote="The wetland is an important natural habitat.",
        definition="the place where a particular type of animal or plant is normally found",
        options=["habitat", "forest", "desert", "meadow"],
        mechanisms={
            "forest": "noun_taxonomy_sibling",
            "desert": "noun_taxonomy_sibling",
            "meadow": "noun_taxonomy_sibling",
        },
    )

    sk_latin = _make_skeleton(
        "statue",
        pos="noun",
        frame="... bronze ____",
        quote="A bronze statue stands in the square.",
        definition="a figure of a person or an animal in stone, metal, etc.",
        options=["statue", "stature", "statute", "status"],
        mechanisms={
            "stature": "noun_latin_root",
            "statute": "noun_latin_root",
            "status": "noun_latin_root",
        },
    )

    eligible = proposer._collect_eligible([sk_dividing, sk_tax, sk_latin], "B2")
    by_word = {e["target_word"]: e for e in eligible}
    assert "dividing" in by_word, eligible
    assert by_word["dividing"]["pos"] == "adj"
    assert by_word["dividing"]["position"] == "attributive"
    assert "habitat" in by_word, eligible
    assert by_word["habitat"]["pos"] == "noun"
    assert "statue" not in by_word, eligible


def test_proposer_includes_prepositional_verb_head_and_prep_all_noun():
    from librarian.linguistics import LinguisticEngine as LE

    proposer = LexicalDistractorProposer(LE)

    sk_dispose = _make_skeleton(
        "disposed",
        pos="phrasal verb",
        frame="... ____ of [something]",
        quote="He has disposed of his old car.",
        definition="to get rid of somebody/something",
        options=["disposed", "removed", "cleared", "shifted"],
        mechanisms={
            "removed": "half_slice_prepositional_verb_head",
            "cleared": "half_slice_prepositional_verb_head",
            "shifted": "half_slice_prepositional_verb_head",
        },
    )
    sk_dispose["base_headword"] = "dispose of"

    sk_prob = _make_skeleton(
        "probability",
        pos="idiom",
        frame="... in all ____",
        quote="In all probability, the train will be delayed.",
        definition="very probably",
        options=["probability", "innocence", "seriousness", "likelihood"],
        mechanisms={
            "innocence": "half_slice_prep_all_noun",
            "seriousness": "half_slice_prep_all_noun",
            "likelihood": "half_slice_prep_all_noun",
        },
    )
    sk_prob["base_headword"] = "in all probability"

    eligible = proposer._collect_eligible([sk_dispose, sk_prob], "B2")
    by_word = {e["target_word"]: e for e in eligible}
    assert "disposed" in by_word, eligible
    assert by_word["disposed"]["pos"] == "verb"
    assert by_word["disposed"]["base_w"] == "dispose"
    assert by_word["disposed"]["syntax_mode"] == "prep"
    assert by_word["disposed"]["syntax_prep"] == "of"

    assert "probability" in by_word, eligible
    assert by_word["probability"]["pos"] == "noun"
    assert by_word["probability"]["base_w"] == "probability"


def test_entry_has_pos_does_not_match_verb_inside_adverb():
    from librarian.linguistics import LinguisticEngine as LE

    proposer = LexicalDistractorProposer(LE)
    assert proposer._is_ldoce_verb("plain") is False
    assert proposer._is_ldoce_verb("ornament") is True


def test_proposer_batch_size_10_distinction_veto_and_consolidated_log(tmp_path, monkeypatch):
    from collections import Counter
    from unittest.mock import patch
    from librarian.config import config
    from librarian.logger import unit_log_context

    engine = _StubEngine()
    engine.ldoce_entries["furniture"] = {"pos": "noun", "pos_all": "noun", "senses": [{"pos": "noun", "grammar": "[uncountable]"}]}
    engine.cefr_map["furniture"] = "A2"
    proposer = LexicalDistractorProposer(engine)
    assert proposer.MAX_BATCH_SIZE == 10

    # 1. Negative self-confession veto drops orthogonal near-key confession, keeps valency_trap
    entry = {
        "id": 1,
        "pos": "noun",
        "base_w": "clutter",
        "target_word": "clutter",
        "is_plural": False,
        "countability": "uncountable",
        "cefr": "B1",
        "anchor": None,
        "anchor_type": "collocation",
        "frame": "... clear up ____",
        "quote": "Please clear up the clutter.",
    }
    raw_sibs = [
        {"word": "equipment", "role": "orthogonal", "distinction": "too broad/synonymous (near-key)"},
        {"word": "clothing", "role": "orthogonal", "distinction": "worn items, not clutter"},
    ]
    surv = proposer._filter_candidates(raw_sibs, entry, banned=set(), batch_used=Counter(), passage_level="B1")
    assert "equipment" not in surv
    assert "clothing" in surv

    # Orthogonal self-confession veto also drops 'clothing'
    surv_confess = proposer._filter_candidates(
        [{"word": "clothing", "role": "orthogonal", "distinction": "too broad/synonymous (near-key)"}],
        entry,
        banned=set(),
        batch_used=Counter(),
        passage_level="B1",
    )
    assert surv_confess == []

    # 2. 12 items split into 2 chunks (10 + 2) with skip_log=True and emit strictly 1 consolidated log
    monkeypatch.setattr(config, "project_root", tmp_path)
    words = [f"item{i}" for i in range(12)]
    sks = [
        _make_skeleton(
            w,
            pos="noun",
            frame="... ____",
            quote=f"Test {w}.",
            definition="test definition",
        )
        for w in words
    ]
    # Stub engine allows all words and skips symbolic fastpath
    monkeypatch.setattr(proposer, "_collect_symbolic_branch_b_seeds", lambda *a, **kw: ([], {}))
    monkeypatch.setattr(proposer, "_is_ldoce_pos", lambda *a, **kw: True)
    seen_calls = []

    def _mock_chat(messages, **kwargs):
        seen_calls.append((messages, kwargs))
        return {"items": []}

    with unit_log_context("Test_Batch10"), patch("librarian.llm.LLMClient.chat", side_effect=_mock_chat):
        proposer.propose_for_skeletons(sks, passage_level="B2", enabled=True)

    assert len(seen_calls) == 2
    assert all(kw.get("skip_log") is True for _, kw in seen_calls)
    out_logs = list((tmp_path / "logs" / "Test_Batch10").glob("*lexical_distractor_propose*.log"))
    assert len(out_logs) == 1
    log_txt = out_logs[0].read_text(encoding="utf-8")
    assert "item0" in log_txt and "item11" in log_txt
    assert '{"distinction": "3-6 word contrast in slot", "role": "opposite|orthogonal|valency_trap", "word": "single_word"}' in log_txt


def test_branch_a_to_inf_and_gerund_keep_non_synonymous_peers_and_emit_syntax_note():
    from collections import Counter
    from librarian.linguistics import LinguisticEngine as LE

    captured = []

    def _cap(messages):
        captured.append(messages[1]["content"])
        return {"items": []}

    proposer = LexicalDistractorProposer(LE, llm_client=_cap)
    entry_refuse = {
        "id": 1,
        "pos": "verb",
        "base_w": "refuse",
        "target_word": "refuse",
        "is_plural": False,
        "transitivity": "transitive",
        "vtag": "VB",
        "cefr": "B1",
        "anchor": "to_inf",
        "anchor_type": "to_inf",
        "syntax_mode": "to_inf",
        "syntax_prep": None,
        "frame": "... ____ to [verb]",
        "slot_sentence": "She ____ to accept the offer.",
        "quote": "She refused to accept the offer.",
        "sense_gloss": "to say or show that you will not do something",
    }
    raw_sibs = [
        {"word": "agree", "role": "opposite"},
        {"word": "promise", "role": "orthogonal"},
        {"word": "avoid", "role": "valency_trap"},
        {"word": "decline", "role": "valency_trap"},
    ]
    surv = proposer._filter_candidates(raw_sibs, entry_refuse, banned=set(), batch_used=Counter(), passage_level="B2")
    assert "agree" in surv, surv
    assert "promise" in surv, surv
    assert "avoid" in surv, surv
    assert "decline" not in surv, surv

    proposer._call_llm([entry_refuse], passage_level="B2")
    assert captured and "ONLY \\\"V-ing\\\"" in captured[0] or "V-ing" in captured[0], captured


def test_branch_a_seeds_capped_at_two_and_dispose_calls_llm():
    from collections import Counter
    from librarian.linguistics import LinguisticEngine as LE

    calls = 0

    def stub_llm(_msgs):
        nonlocal calls
        calls += 1
        return {
            "items": [
                {
                    "id": 1,
                    "word": "dispose",
                    "siblings": [
                        {"word": "retain", "role": "opposite"},
                        {"word": "transfer", "role": "orthogonal"},
                        {"word": "donate", "role": "orthogonal"},
                    ],
                }
            ]
        }

    sk_dispose = _make_skeleton(
        "dispose",
        pos="verb",
        frame="... ____ of [something]",
        quote="He needs to dispose of his old furniture.",
        definition="to get rid of somebody/something",
    )
    sk_dispose["anchor_type"] = "prep"
    sk_dispose["context_anchor"] = "of"

    proposer = LexicalDistractorProposer(LE, llm_client=stub_llm)
    entry = proposer._collect_eligible([sk_dispose], "B2")[0]
    seeds, mech_map = proposer._collect_symbolic_branch_a_seeds(entry, set(), Counter(), "B2")
    assert len(seeds) <= 2, (seeds, mech_map)
    assert list(mech_map.values()).count("symbolic_antonym") <= 1, mech_map
    assert sum(1 for m in mech_map.values() if m in ("symbolic_prep_trap", "symbolic_cxn_trap")) <= 1, mech_map

    updated = proposer.propose_for_skeletons([sk_dispose], passage_level="B2", enabled=True)
    assert updated == 1
    assert calls == 1
    assert proposer.last_stats["symbolic_fastpath_count"] == 0
    assert sk_dispose["prescribed_options"][0] == "dispose"
    assert len(sk_dispose["prescribed_options"]) == 4


def test_hybrid_prep_about_and_symbolic_prep_trap_blocks_non_core_obscure_words():
    from collections import Counter
    from librarian.linguistics import LinguisticEngine as LE

    proposer = LexicalDistractorProposer(LE)

    sk_anxious = _make_skeleton(
        "anxious",
        pos="adj",
        frame="... ____ about [something]",
        quote="Parents are naturally anxious about their children.",
        definition="feeling worried or nervous",
    )
    sk_anxious["anchor_type"] = "prep"
    sk_anxious["context_anchor"] = "about"
    entry_anxious = proposer._collect_eligible([sk_anxious], "B2")[0]
    assert entry_anxious["syntax_mode"] == "prep"
    assert entry_anxious["syntax_prep"] == "about"

    sk_object = _make_skeleton(
        "object",
        pos="verb",
        frame="... ____ to [something]",
        quote="Local residents strongly object to the new road.",
        definition="to say that you disagree with or oppose something",
    )
    sk_object["anchor_type"] = "prep"
    sk_object["context_anchor"] = "to"
    entry_object = proposer._collect_eligible([sk_object], "B2")[0]
    seeds, mech_map = proposer._collect_symbolic_branch_a_seeds(entry_object, set(), Counter(), "B2")
    assert "carp" not in seeds, (seeds, mech_map)


def test_soft_cefr_tier1_backfills_only_when_tier0_short_and_blocks_extreme_jumps():
    from collections import Counter
    from librarian.linguistics import LinguisticEngine as LE

    proposer = LexicalDistractorProposer(LE)
    sk_ev = _make_skeleton(
        "evidence",
        pos="noun",
        frame="... strong ____",
        quote="There is strong evidence of climate change.",
        definition="the facts, signs or objects that make you believe that something is true",
    )

    # A2 passage: C1 words (intuition, guidance) must stay hard-rejected even in Tier 1
    entry_a2 = proposer._collect_eligible([sk_ev], "A2")[0]
    surv_a2 = proposer._filter_candidates(
        [
            {"word": "intuition", "role": "orthogonal"},
            {"word": "guidance", "role": "orthogonal"},
        ],
        entry_a2,
        banned=set(),
        batch_used=Counter(),
        passage_level="A2",
    )
    assert surv_a2 == [], surv_a2

    # B1 passage: Tier 0 (<= B2) always comes first; C1 backfills only when Tier 0 < 3
    entry_b1 = proposer._collect_eligible([sk_ev], "B1")[0]
    surv_full_t0 = proposer._filter_candidates(
        [
            {"word": "intuition", "role": "orthogonal"},
            {"word": "advice", "role": "orthogonal"},
            {"word": "progress", "role": "orthogonal"},
            {"word": "research", "role": "orthogonal"},
        ],
        entry_b1,
        banned=set(),
        batch_used=Counter(),
        passage_level="B1",
    )
    assert "intuition" not in surv_full_t0, surv_full_t0
    assert len(surv_full_t0) == 3, surv_full_t0

    surv_backfill = proposer._filter_candidates(
        [
            {"word": "intuition", "role": "orthogonal"},
            {"word": "advice", "role": "orthogonal"},
            {"word": "progress", "role": "orthogonal"},
        ],
        entry_b1,
        banned=set(),
        batch_used=Counter(),
        passage_level="B1",
    )
    assert len(surv_backfill) == 3, surv_backfill
    assert surv_backfill[-1] == "intuition", surv_backfill


def test_verb_obj_prep_branch_a_and_transitivity_flags_for_homograph_verbs():
    from collections import Counter
    from librarian.linguistics import LinguisticEngine as LE

    proposer = LexicalDistractorProposer(LE)
    assert proposer._verb_transitivity_flags("state")[0] is True

    sk_interp = _make_skeleton(
        "interpret",
        pos="verb",
        frame="... ____ [something] as [something]",
        quote="The data can be interpreted as a warning.",
        definition="to decide that something has a particular meaning and to understand it in this way",
    )
    sk_help = _make_skeleton(
        "help",
        pos="verb",
        frame="... ____ [someone] with [something]",
        quote="She helped him with his homework.",
        definition="to make it easier or possible for somebody to do something",
    )
    sk_grant = _make_skeleton(
        "grant",
        pos="verb",
        frame="... ____ [someone] [something]",
        quote="The committee granted them a loan.",
        definition="to agree to give somebody what they ask for",
    )
    for sk in (sk_interp, sk_help, sk_grant):
        sk["anchor_type"] = "collocation"
    eligible = proposer._collect_eligible([sk_interp, sk_help, sk_grant], "B2")
    by_w = {e["base_w"]: e for e in eligible}
    assert "grant" not in by_w
    assert by_w["interpret"]["syntax_mode"] == "v_obj_pp"
    assert by_w["interpret"]["syntax_prep"] == "as"
    assert by_w["help"]["syntax_mode"] == "v_obj_pp"
    assert by_w["help"]["syntax_prep"] == "with"

    surv = proposer._filter_candidates(
        [
            {"word": "describe", "role": "valency_trap"},
            {"word": "explain", "role": "valency_trap"},
            {"word": "clarify", "role": "valency_trap"},
            {"word": "assess", "role": "orthogonal"},
            {"word": "attribute", "role": "orthogonal"},
            {"word": "grant", "role": "orthogonal"},
        ],
        by_w["interpret"],
        banned=set(),
        batch_used=Counter(),
        passage_level="B2",
    )
    for bad in ("describe", "explain", "clarify", "assess"):
        assert bad not in surv, (bad, surv)
    assert "attribute" in surv and "grant" in surv, surv


def test_fam4_trivalent_symbolic_distractors_quality_and_no_intransitive_leak():
    from librarian.linguistics import LinguisticEngine as LE

    c_interp, sp_interp = LE.get_construction_contrast_distractors(
        "interpret",
        pos="verb",
        context_anchor="as",
        anchor_type="v_obj_pp",
        quote="The data can be interpreted as a warning.",
    )
    assert len(c_interp) == 3, c_interp
    assert sp_interp and sp_interp.get("family_id") == "FAM4_TRIVALENT_V_OBJ_PREP"
    for bad in ("describe", "assess", "regard", "define", "explain", "clarify", "frame"):
        assert bad not in c_interp, (bad, c_interp)

    c_prev, _ = LE.get_construction_contrast_distractors(
        "prevent",
        pos="verb",
        context_anchor="from",
        anchor_type="v_obj_pp",
        quote="Rules prevent people from entering.",
    )
    assert len(c_prev) == 3, c_prev
    assert "appear" not in c_prev, c_prev

    c_dep, _ = LE.get_construction_contrast_distractors(
        "deprive",
        pos="verb",
        context_anchor="of",
        anchor_type="v_obj_pp",
        quote="They were deprived of their basic rights.",
    )
    assert len(c_dep) == 3, c_dep


def test_patterns_outrank_collocations_and_no_symbolic_prep_trap_direct_synonyms():
    from collections import Counter
    from librarian.linguistics import LinguisticEngine as LE

    proposer = LexicalDistractorProposer(LE)

    # 1. inadequate: pattern `inadequate for something` must beat collocation `at`
    inad_ent = LE.get_ldoce_entry("inadequate") or {}
    inad_s0 = inad_ent["senses"][0]
    inad_frame = LE._project_sense_minimal_slot(
        locked_sense=inad_s0,
        final_target="inadequate",
        base_word="inadequate",
        canonical_pos="adj",
        best_pattern="inadequate for something",
        distractors=["proficient", "acceptable"],
    )
    assert inad_frame and " for " in inad_frame and " at " not in inad_frame, inad_frame

    inad_sk = _make_skeleton(
        "inadequate",
        pos="adj",
        frame=inad_frame,
        quote="The system is inadequate for the tasks.",
        definition="not enough; not good enough",
    )
    inad_sk["anchor_type"] = "prep"
    inad_sk["context_anchor"] = "for"
    inad_entry = proposer._collect_eligible([inad_sk], "B2")[0]
    inad_seeds, inad_mechs = proposer._collect_symbolic_branch_a_seeds(inad_entry, set(), Counter(), "B2")
    assert "insufficient" not in {s.lower() for s in inad_seeds}, (inad_seeds, inad_mechs)
    assert all(m == "symbolic_antonym" for m in inad_mechs.values()), inad_mechs

    # 2. pleas: pattern `plea for something` must beat collocation `plea by`
    plea_ent = LE.get_ldoce_entry("plea") or {}
    plea_s0 = plea_ent["senses"][0]
    plea_frame = LE._project_sense_minimal_slot(
        locked_sense=plea_s0,
        final_target="pleas",
        base_word="plea",
        canonical_pos="noun",
        is_plural_noun=True,
        best_pattern="plea for something",
        distractors=["mandates", "indictments"],
    )
    assert plea_frame and " for " in plea_frame and " by " not in plea_frame, plea_frame

    plea_sk = _make_skeleton(
        "pleas",
        pos="noun",
        frame=plea_frame,
        quote="She made an impassioned plea for help.",
        definition="a serious emotional request, especially for something needing action now",
    )
    plea_sk["base_headword"] = "plea"
    plea_sk["anchor_type"] = "prep"
    plea_sk["context_anchor"] = "for"
    plea_entry = proposer._collect_eligible([plea_sk], "B2")[0]
    plea_seeds, plea_mechs = proposer._collect_symbolic_branch_a_seeds(plea_entry, set(), Counter(), "B2")
    assert "appeals" not in {s.lower() for s in plea_seeds} and "appeal" not in {s.lower() for s in plea_seeds}
    assert all(m == "symbolic_antonym" for m in plea_mechs.values()), plea_mechs


def test_realm_old_dist_backfill_screens_territory_double_key():
    from librarian.linguistics import LinguisticEngine as LE

    # `province` shares 3 bridges (area, region, sector) with `realm` and is rightly blocked by 1-hop;
    # when LLM yields only 2 survivors (`niche`, `perimeter`), unscreened `territory` in old_dists
    # must ALSO be screened and blocked from sneaking back into prescribed_options.
    sk_partial = _make_skeleton(
        "realm",
        pos="noun",
        frame="... in the ____ of [something]",
        quote="theoretical problems in the realm of quantum physics",
        definition="an area of activity, interest or knowledge",
        options=["realm", "territory", "wardrobe", "granite"],
    )
    sk_partial["anchor_type"] = "prep"
    sk_partial["context_anchor"] = "of"
    proposer_partial = LexicalDistractorProposer(
        LE,
        llm_client=lambda _m: {
            "items": [
                {
                    "id": 1,
                    "word": "realm",
                    "siblings": [
                        {"word": "province", "role": "orthogonal"},
                        {"word": "region", "role": "orthogonal"},
                        {"word": "niche", "role": "orthogonal"},
                        {"word": "perimeter", "role": "orthogonal"},
                    ],
                }
            ]
        },
    )
    proposer_partial.propose_for_skeletons([sk_partial], passage_level="C1", enabled=True)
    assert "niche" in sk_partial["prescribed_options"] and "perimeter" in sk_partial["prescribed_options"]
    assert "territory" not in sk_partial["prescribed_options"], sk_partial["prescribed_options"]


def test_all_valency_trap_mislabeled_peers_demoted_not_dropped():
    """When the LLM labels every sibling as 'valency_trap', demote unverified ones to 'orthogonal'
    so clean peers survive while true synonym double-keys (e.g. 'conflict') are still blocked."""
    from collections import Counter
    from librarian.linguistics import LinguisticEngine as LE

    if not LE._ensure_ldoce_conn():
        return

    entry = {
        "id": 1,
        "sk_idx": 0,
        "pos": "noun",
        "target_word": "collision",
        "base_w": "collision",
        "is_plural": False,
        "countability": "countable",
        "def": "an accident in which two vehicles or people crash into each other",
        "quote": "There was a collision with a bus.",
        "frame": "... ____ with [someone/something]",
        "anchor": "with",
        "anchor_type": "prep",
        "syntax_mode": "prep",
        "syntax_prep": "with",
        "symbolic_valency_traps": [],
    }
    raw = [
        {"word": w, "role": "valency_trap"}
        for w in ("encounter", "argument", "agreement", "overlap", "conflict", "merger")
    ]
    proposer = LexicalDistractorProposer(LE)
    survivors = proposer._filter_candidates(raw, entry, banned=set(), batch_used=Counter(), passage_level="B2")
    assert "conflict" not in survivors, survivors
    assert len(survivors) == 3, survivors
    assert set(survivors) <= {"encounter", "argument", "agreement", "overlap", "merger"}, survivors


def test_dual_countability_noun_allows_uncountable_peers_in_the_slot():
    """Dual-countability nouns (e.g. trembling/tremble: [countable, uncountable]) allow uncountable
    peers in 'the ____' slots, while 'a ____' singular-determiner slots still reject them."""
    from collections import Counter
    from librarian.linguistics import LinguisticEngine as LE

    if not LE._ensure_ldoce_conn():
        return

    proposer = LexicalDistractorProposer(LE)
    assert proposer._noun_allows_uncountable("trembling") is True

    raw = [
        {"word": "stillness", "role": "opposite"},
        {"word": "stability", "role": "opposite"},
        {"word": "numbness", "role": "orthogonal"},
    ]

    sk_the = _make_skeleton(
        "trembling",
        pos="noun",
        frame="She tried to control the ____ in her legs.",
        quote="She tried to control the trembling in her legs.",
        definition="a feeling, movement or sound of trembling",
        options=["trembling", "steadiness", "feeling", "cognition"],
    )
    eligible_the = proposer._collect_eligible([sk_the], passage_level="B2")
    assert eligible_the and eligible_the[0]["allows_uncountable"] is True
    surv_the = proposer._filter_candidates(raw, eligible_the[0], banned=set(), batch_used=Counter(), passage_level="B2")
    assert "stillness" in surv_the and "stability" in surv_the and "numbness" in surv_the, surv_the

    sk_a = _make_skeleton(
        "trembling",
        pos="noun",
        frame="She felt a ____ in her legs.",
        quote="She felt a trembling in her legs.",
        definition="a feeling, movement or sound of trembling",
        options=["trembling", "steadiness", "feeling", "cognition"],
    )
    eligible_a = proposer._collect_eligible([sk_a], passage_level="B2")
    assert eligible_a and eligible_a[0]["allows_uncountable"] is False
    surv_a = proposer._filter_candidates(raw, eligible_a[0], banned=set(), batch_used=Counter(), passage_level="B2")
    assert "stillness" not in surv_a, surv_a


def test_prep_phrase_hybrid_nomination_and_gates():
    """Open-semantic preposition-headed phrases ride in LexicalDistractorProposer with hard gates."""
    from librarian.linguistics import LinguisticEngine as LE

    if not LE._ensure_ldoce_conn():
        return

    sk_for_good = _make_skeleton(
        "for good",
        pos="phrase",
        frame="This time she's leaving ____.",
        quote="This time she's leaving for good.",
        definition="permanently",
        options=["for good", "by far", "at most", "in part"],
    )
    sk_in_short = _make_skeleton(
        "in short",
        pos="phrase",
        frame="They are, ____, the most influential works of the century.",
        quote="They are, in short, the most influential works of the century.",
        definition="in a few words",
        options=["in short", "after all", "in fact", "in addition"],
    )
    sk_in_short["anchor_type"] = "discourse"
    sk_long_run = _make_skeleton(
        "in the long run",
        pos="phrase",
        frame="Cutting corners may save money now, but it costs more ____.",
        quote="Cutting corners may save money now, but it costs more in the long run.",
        definition="at a later time in the future; eventually",
        options=["in the long run", "in the last analysis", "in the box seat", "in the same breath"],
    )
    sk_in_terms_of = _make_skeleton(
        "in terms of",
        pos="phrase",
        frame="Measured ____ quality, this model leads.",
        quote="Measured in terms of quality, this model leads.",
        definition="used to indicate the aspect of something being considered",
        options=["in terms of", "by means of", "in favor of", "in spite of"],
    )
    sk_take_place = _make_skeleton(
        "take place",
        pos="phrase",
        frame="The symposium will ____ in Geneva.",
        quote="The symposium will take place in Geneva.",
        definition="to happen, especially after previously being arranged or planned",
        options=["take place", "take flight", "take form", "take note"],
    )

    def stub_llm(_msgs):
        return {
            "items": [
                {
                    "id": 1,
                    "word": "for good",
                    "siblings": [
                        {"word": "by little", "role": "orthogonal"},
                        {"word": "so far", "role": "orthogonal"},
                        {"word": "for now", "role": "opposite"},
                        {"word": "for sure", "role": "orthogonal"},
                        {"word": "for once", "role": "orthogonal"},
                    ],
                },
                {
                    "id": 2,
                    "word": "in short",
                    "siblings": [
                        {"word": "in essence", "role": "orthogonal"},
                        {"word": "in depth", "role": "opposite"},
                        {"word": "in general", "role": "orthogonal"},
                        {"word": "in theory", "role": "orthogonal"},
                    ],
                },
                {
                    "id": 3,
                    "word": "in the long run",
                    "siblings": [
                        {"word": "in the middle of", "role": "orthogonal"},
                        {"word": "in the short term", "role": "opposite"},
                        {"word": "in the first place", "role": "orthogonal"},
                    ],
                },
            ]
        }

    proposer = LexicalDistractorProposer(LE, llm_client=stub_llm)
    eligible = proposer._collect_eligible(
        [sk_for_good, sk_in_short, sk_long_run, sk_in_terms_of, sk_take_place],
        passage_level="B2",
    )
    by_tw = {e["target_word"]: e for e in eligible}
    assert set(by_tw.keys()) == {"for good", "in short", "in the long run"}, by_tw
    assert all(e["pos"] == "prep_phrase" for e in by_tw.values())

    updated = proposer.propose_for_skeletons(
        [sk_for_good, sk_in_short, sk_long_run, sk_in_terms_of, sk_take_place],
        passage_level="B2",
        enabled=True,
    )
    assert updated == 3

    assert sk_for_good["prescribed_options"] == ["for good", "for now", "for sure", "for once"]
    assert all(v == "llm_phrase_taxonomy" for v in sk_for_good["distractor_mechanisms"].values())

    assert sk_in_short["prescribed_options"] == ["in short", "in depth", "in general", "in theory"]
    assert "in essence" not in sk_in_short["prescribed_options"]
    assert all(v == "llm_phrase_taxonomy" for v in sk_in_short["distractor_mechanisms"].values())

    assert "in the middle of" not in sk_long_run["prescribed_options"]
    assert "in the short term" in sk_long_run["prescribed_options"]
    assert "in the first place" in sk_long_run["prescribed_options"]
    assert len(sk_long_run["prescribed_options"]) == 4



