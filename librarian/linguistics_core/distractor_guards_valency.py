"""Preposition government, valency frames, and syntactic slot clash evaluation."""

from __future__ import annotations

import functools
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from .linguistic_rules_loader import (
    get_academic_adj_families,
    get_adj_prep_valency_map,
    get_adjunct_prep_pairs,
    get_anchor_stopwords,
    get_collective_noun_ontology,
    get_gradability_rules,
    get_noun_taxonomy_exclusion,
    get_register_banned_words,
    get_typical_complement_preps,
)


class DistractorGuardsValencyMixin:
    """Guards for preposition government, valency complementation, and syntactic slot clashes."""

    _STANDARD_PREPOSITIONS = {
        "into", "to", "of", "for", "with", "in", "on", "from", "at", "by",
        "about", "towards", "against", "over", "between", "through", "under", "upon"
    }

    _LOW_LEVEL_GIVEAWAY_CLASHES = frozenset({
        "adj_only_before_noun_in_predicative_slot",
        "adj_not_before_noun_in_attributive_slot",
        "uncountable_noun_in_countable_slot",
        "countable_singular_noun_in_uncountable_slot",
        "non_inverting_candidate_in_fronted_inversion_slot",
        "non_gradable_adj_in_scalar_adverb_slot",
    })

    _bbi_valency_cache: Dict[Tuple[str, str], Optional[Dict[str, Any]]] = {}
    _bbi_meta_cache: Dict[Tuple[str, str], Optional[Tuple[List[Dict[str, Any]], str]]] = {}

    @classmethod
    def _get_bbi_meta(cls, word: str, pos: str) -> Optional[Tuple[List[Dict[str, Any]], str]]:
        """Return `(sense_blocks, usage_note)` from `pedlex_bbi_valency` with schema fallback."""
        if not word or not pos or cls._is_ldoce_disabled():
            return None
        p_norm = str(pos).strip().lower()
        p_norm = {"n": "noun", "v": "verb", "adj": "adjective", "adv": "adverb"}.get(p_norm, p_norm)
        if p_norm not in ("noun", "verb", "adjective", "adverb"):
            return None
        w_clean = re.sub(r"\[.*?\]|\(.*?\)", "", str(word).lower()).strip()
        if not w_clean:
            return None
        key = (w_clean, p_norm)
        if key in cls._bbi_meta_cache:
            return cls._bbi_meta_cache[key]

        res: Optional[Tuple[List[Dict[str, Any]], str]] = None
        if cls._ldoce_conn is None:
            cls.get_ldoce_entry("the")
        if cls._ldoce_conn and cls._ldoce_table_exists("pedlex_bbi_valency"):
            try:
                row = cls._ldoce_conn.execute(
                    "SELECT sense_blocks, usage_note FROM pedlex_bbi_valency WHERE word = ? AND pos = ? LIMIT 1",
                    (w_clean, p_norm),
                ).fetchone()
                if row:
                    blocks = json.loads(row[0] or "[]")
                    usage = str(row[1] or "")
                    res = (blocks if isinstance(blocks, list) else [], usage)
            except Exception:
                res = None
        cls._bbi_meta_cache[key] = res
        return res

    @classmethod
    def get_bbi_usage_note(cls, word: str, pos: str) -> str:
        """Return BBI 3rd Ed. `usage_note` for `(word, pos)` (or empty string if absent)."""
        meta = cls._get_bbi_meta(word, pos)
        return meta[1] if meta else ""

    @classmethod
    def get_bbi_sense_blocks(
        cls,
        word: str,
        pos: str,
        definition: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return BBI 3rd Ed. `sense_blocks` for `(word, pos)`.
        When `definition` is provided and >= 2 non-misc named blocks exist, aligns by
        content-token overlap (exact match or shared 5-char stem prefix) against `gloss`.
        """
        meta = cls._get_bbi_meta(word, pos)
        if not meta:
            return []
        blocks = meta[0]
        non_misc = [b for b in blocks if isinstance(b, dict) and not b.get("is_misc")]
        if not non_misc:
            return [b for b in blocks if isinstance(b, dict)]
        named = [b for b in non_misc if str(b.get("gloss") or "").strip()]
        if not definition or len(named) < 2:
            return non_misc

        _stop = {
            "the", "and", "for", "with", "from", "that", "this", "into", "onto",
            "about", "used", "something", "somebody", "someone", "one", "more",
            "than", "which", "have", "has", "being", "make", "made",
        }
        def _tokens(txt: str) -> Set[str]:
            return {
                t for t in re.findall(r"[a-z]+", str(txt or "").lower())
                if len(t) >= 3 and t not in _stop
            }

        def_toks = _tokens(definition)
        if not def_toks:
            return non_misc

        def _overlap_score(gloss: str) -> int:
            g_toks = _tokens(gloss)
            if not g_toks:
                return 0
            score = 0
            for gt in g_toks:
                if gt in def_toks:
                    score += 1
                elif len(gt) >= 5 and any(len(dt) >= 5 and dt[:5] == gt[:5] for dt in def_toks):
                    score += 1
            return score

        scored = [(b, _overlap_score(str(b.get("gloss") or ""))) for b in named]
        max_score = max((sc for _, sc in scored), default=0)
        if max_score < 1:
            return non_misc
        unnamed = [b for b in non_misc if not str(b.get("gloss") or "").strip()]
        return [b for b, sc in scored if sc == max_score] + unnamed

    @classmethod
    def get_bbi_valency(cls, word: str, pos: str) -> Optional[Dict[str, Any]]:
        """
        Return headword+POS valency & collocation data from `pedlex_bbi_valency` (BBI 3rd Ed.).
        Returns None when PedLex is disabled, the table is absent, or (word, pos) is missing.
        """
        if not word or not pos or cls._is_ldoce_disabled():
            return None
        p_norm = str(pos).strip().lower()
        p_norm = {"n": "noun", "v": "verb", "adj": "adjective", "adv": "adverb"}.get(p_norm, p_norm)
        if p_norm not in ("noun", "verb", "adjective", "adverb"):
            return None
        w_clean = re.sub(r"\[.*?\]|\(.*?\)", "", str(word).lower()).strip()
        if not w_clean:
            return None
        key = (w_clean, p_norm)
        if key in cls._bbi_valency_cache:
            return cls._bbi_valency_cache[key]

        res: Optional[Dict[str, Any]] = None
        if cls._ldoce_conn is None:
            cls.get_ldoce_entry("the")
        if cls._ldoce_conn and cls._ldoce_table_exists("pedlex_bbi_valency"):
            try:
                row = cls._ldoce_conn.execute(
                    "SELECT verb_codes, prep_patterns, tr_prep_patterns, comp_patterns, verb_collocs, adj_collocs "
                    "FROM pedlex_bbi_valency WHERE word = ? AND pos = ? LIMIT 1",
                    (w_clean, p_norm),
                ).fetchone()
                if row:
                    res = {
                        "word": w_clean,
                        "pos": p_norm,
                        "verb_codes": json.loads(row[0] or "[]"),
                        "prep_patterns": json.loads(row[1] or "[]"),
                        "tr_prep_patterns": json.loads(row[2] or "[]"),
                        "comp_patterns": json.loads(row[3] or "[]"),
                        "verb_collocs": json.loads(row[4] or "[]"),
                        "adj_collocs": json.loads(row[5] or "[]"),
                    }
            except Exception:
                res = None
        cls._bbi_valency_cache[key] = res
        return res

    @classmethod
    def is_ditransitive_prep_verb(cls, verb: str, prep: str) -> bool:
        """
        Determines whether `verb` governs `V + [sb/sth] + prep` via PedLex `gramexa`/`patterns`
        (falling back to WordNet/verb-prep patterns when PedLex is disabled).
        """
        v_low = (verb or "").strip().lower()
        p_low = (prep or "").strip().lower()
        if not v_low or not p_low or " " in v_low:
            return False
        return _cached_is_ditransitive_prep_verb(cls, v_low, p_low, bool(cls.get_ldoce_entry("the")))

    @classmethod
    def is_human_noun(cls, word: str, include_groups: bool = True) -> bool:
        """
        Determines whether `word` denotes a human person (or human group when `include_groups=True`)
        via OEWN `noun.person` / `noun.group` supersenses.
        """
        w_low = (word or "").strip().lower()
        if not w_low or " " in w_low:
            return False
        return _cached_is_human_noun(cls, w_low, include_groups)

    @classmethod
    def is_stative_participle(cls, word_form: str, lemma: Optional[str] = None) -> bool:
        """
        Determines whether an `-ed`/`-en` participle functions as a lexicalized stative/adjectival
        predicate (`married`, `embarrassed`, `exhausted`, `located`, `accustomed`) via PedLex `adj`
        entries and OEWN fallback.
        """
        wf_low = (word_form or "").strip().lower()
        lem_low = (lemma or wf_low).strip().lower()
        if not wf_low:
            return False
        return _cached_is_stative_participle(cls, wf_low, lem_low, bool(cls.get_ldoce_entry("the")))

    @classmethod
    def is_currency_unit_word(cls, word: str, definition: Optional[str] = None) -> bool:
        """
        Determines whether `word` (in its primary WordNet noun sense or locked definition)
        is a currency/monetary unit (`pence`, `dollar`, `euro`, `pound [monetary unit]`)
        so vocabulary quizzes can exclude pure currency units while keeping them in extraction.
        """
        w_low = (word or "").strip().lower()
        if not w_low or " " in w_low:
            return False
        if _cached_is_currency_unit_wn(cls, w_low):
            return True
        if definition:
            d_low = str(definition).lower()
            if re.search(
                r"\b(?:unit of money|monetary unit|plural of penny|standard unit of money|unit of currency)\b",
                d_low,
            ):
                return True
        return False

    _UNTESTABLE_GENERAL_EXEMPT = frozenset({
        "predator", "prey", "carnivore", "herbivore", "omnivore", "mammal", "reptile",
        "amphibian", "vertebrate", "invertebrate", "species", "subspecies", "wildlife",
        "livestock", "cattle", "poultry", "parasite", "pest", "crop", "weed", "vegetation",
        "foliage", "flora", "fauna", "creature", "organism", "beast", "animal", "plant",
        "tree", "flower", "shrub", "bush", "herb", "grass", "moss", "fern", "fungus",
        "bird", "fish", "insect", "fruit", "vegetable", "grain", "cereal", "seed", "root",
        "leaf", "branch", "stem", "bark", "petal", "pollen", "nectar", "habitat", "forest",
        "jungle", "woodland", "meadow", "pasture", "orchard", "garden",
        "metal", "mineral", "element", "substance", "compound", "acid", "rock", "stone",
        "iron", "gold", "silver", "steel", "salt", "gas", "oil", "coal", "water", "ice",
        "steam", "wood", "timber", "lumber",
        "second", "minute", "hour", "day", "week", "month", "year", "decade", "century",
        "era", "age", "period", "moment", "instant", "degree", "level", "point", "foot",
        "hand", "step", "pace",
    })

    @classmethod
    def is_untestable_quiz_target(
        cls,
        word: str,
        pos: Optional[str] = None,
        definition: Optional[str] = None,
    ) -> bool:
        """
        Determines whether `word` belongs to an untestable/interchangeable category for
        vocabulary quizzes (while keeping it in wiki extraction):
        1. Currency units (`pence`, `shilling`, `euro`)
        2. Pure abbreviations (`kg`, `mph`)
        3. Geopolitical/proper nouns (`france`, `celsius`)
        4. Calendar names (`monday`, `january`)
        5. Measurement units (`inch`, `ounce`, `hectare`, `kilogram`, `litre`)
        6. Chemical elements/minerals/alkaloids (`nicotine`, `tungsten`, `granite`)
        7. Specific flower/plant/animal species (`puma`, `deer`, `viper`, `tulip`, `blackberry`, `oak`)
        """
        w_low = (word or "").strip().lower()
        if not w_low or " " in w_low:
            return False

        # 1. Currency units
        if cls.is_currency_unit_word(w_low, definition=definition):
            return True

        # 2. Pure abbreviations
        d_low = str(definition or "").strip().lower()
        if d_low and re.search(
            r"\b(?:written\s+)?abbreviation\s+(?:of|for)\b|\bshort\s+form\s+of\b",
            d_low,
        ):
            return True
        entry = cls.get_ldoce_entry(w_low) if hasattr(cls, "get_ldoce_entry") else None
        if isinstance(entry, dict) and (
            entry.get("kind") == "abbreviation" or entry.get("is_abbreviation")
        ):
            return True

        # 3. POS gate: only filter noun-like targets for categories 3-7
        if pos:
            p_low = str(pos).strip().lower()
            if "noun" not in p_low and p_low != "n":
                return False

        # 4. General/ecological/material/time exemption set
        if w_low in cls._UNTESTABLE_GENERAL_EXEMPT:
            return False

        # 5. Measurement-unit definition fast-path
        if d_low and re.search(
            r"\b(?:unit of (?:measurement|length|weight|mass|area|volume|capacity|temperature|distance)|metric unit|imperial unit)\b",
            d_low,
        ):
            return True

        # 6. Cached OEWN taxonomic classifier + sense-alignment check
        cat = _cached_untestable_quiz_wn_category(cls, w_low)
        if not cat:
            return False
        if cat in ("proper_noun", "calendar"):
            return True
        if not d_low:
            return True
        if cat == "measurement_unit":
            return bool(re.search(
                r"\b(?:unit|measure|weight|length|distance|area|volume|capacity|temperature|equal to|gram|metre|meter|litre|liter|inch|foot|mile|ounce|pound|ton|degree)\b",
                d_low,
            ))
        if cat == "chem_mineral":
            return bool(re.search(
                r"\b(?:chemical|element|metal|gas|mineral|rock|substance|poison|alkaloid|compound|acid|stone)\b",
                d_low,
            ))
        if cat == "species":
            return bool(re.search(
                r"\b(?:animal|mammal|bird|fish|snake|reptile|insect|spider|worm|creature|cat|dog|deer|bear|fox|wolf|whale|shark|dolphin|frog|plant|flower|tree|bush|shrub|herb|grass|fruit|berry|nut|vegetable|fungus|mushroom|moss|fern|wood|species|breed)\b",
                d_low,
            ))
        return False

    @classmethod
    def is_attested_pedlex_pos(cls, word: str, pos: str) -> bool:
        """
        Verifies that `word` has an attested `pos` ('verb'|'noun'|'adj'|'adv') entry in PedLex
        when `word` exists in PedLex, preventing noun-only entries (`pencil`, `gift`) from leaking
        into verb distractors or adjective-only entries (`defensive`) from leaking into nouns.
        """
        w_low = (word or "").strip().lower()
        p_low = (pos or "").strip().lower()
        if not w_low or " " in w_low or not p_low:
            return False
        return _cached_is_attested_pedlex_pos(cls, w_low, p_low, bool(cls.get_ldoce_entry("the")))

    @classmethod
    def is_attested_pedlex_verb(cls, word: str) -> bool:
        """
        Verifies that `word` has an attested verb headword entry in PedLex (`w` or `w_1..w_4`).
        Returns True when PedLex is disabled.
        """
        return cls.is_attested_pedlex_pos(word, "verb")

    @classmethod
    def is_primary_verb_head(cls, word: str) -> bool:
        """
        Determines whether `word` is primarily a verb (used to distinguish `Verb + NP`
        collocations from `Noun/Adj + Noun` compounds in isolated phrases) via PedLex
        primary POS with WordNet fallback.
        """
        w_low = (word or "").strip().lower()
        if not w_low or " " in w_low:
            return False
        return _cached_is_primary_verb_head(cls, w_low, bool(cls.get_ldoce_entry("the")))

    @classmethod
    def is_morphological_plural_noun(
        cls, word: str, prof: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Determines whether `word` is a morphologically plural noun via PedLex `<gram>`
        and OEWN noun-synset lemma lookup (distinguishing singulars like `status`, `lens`,
        `chaos`, `series` from inflected/irregular/pluralia-tantum nouns like `overalls`,
        `children`, `criteria`, `students`).
        """
        w_low = (word or "").strip().lower()
        if not w_low or " " in w_low:
            return False
        p = prof if prof is not None else cls.get_word_gram_profile(w_low, pos="noun")
        if p.get("pure_uncountable"):
            return False
        if p.get("pure_plural"):
            # PedLex `[usually plural]` marks usage preference on singular headwords ('headlight', 'stocking', 'goody');
            # only treat the surface string as already morphologically plural if it ends in 's' or equals its own plural.
            if w_low.endswith("s") or cls.pluralize_noun(w_low).lower() == w_low:
                return True
        wn = cls.get_wordnet()
        if wn:
            syns = wn.synsets(w_low, pos="n")
            if syns:
                all_lemmas = {lem.lower() for s in syns for lem in s.lemmas()}
                return w_low not in all_lemmas
        return (cls.lemma_of(w_low) or w_low).lower() != w_low

    @classmethod
    def _has_post_head_governed_prep(cls, word: str, prep: str, pos: Optional[str] = None) -> bool:
        """
        Checks whether `word` governs `prep` in post-head position (`word + prep`),
        distinguishing post-nominal complementation (`insight into`, `solution to`) from
        pre-nominal adjuncts (`in crisis`, `at risk`).
        """
        w = (word or "").strip().lower()
        p = (prep or "").strip().lower()
        if not w or not p:
            return False
        if cls.lookup_ldoce_phrase(f"{w} {p}"):
            return True
        entry = cls.get_ldoce_entry(w)
        if not entry:
            return False
        post_re = re.compile(rf"\b{re.escape(w)}(?:s|es)?\s+(?:\w+\s+)?{re.escape(p)}\b", re.IGNORECASE)
        f_code = f"F_{p}".lower()
        for s in entry.get("senses", []):
            s_pos = str(s.get("pos") or entry.get("pos") or "").lower()
            if pos and "noun" in str(pos).lower() and s_pos and "noun" not in s_pos:
                continue
            for code in (s.get("syntax_codes") or []):
                if isinstance(code, str) and code.lower() == f_code:
                    return True
            all_pats = list(s.get("patterns") or []) + [
                b.get("pattern", "") for b in (s.get("pattern_bundles") or []) if isinstance(b, dict)
            ]
            for pat in all_pats:
                if isinstance(pat, str) and post_re.search(pat):
                    return True
        # 4. BBI 3rd Ed. (`pedlex_bbi_valency`) — verbs & adjectives only (noun prep_patterns include pre-nominal 'in a crisis')
        if (pos or "").strip().lower() in ("verb", "v", "adjective", "adj"):
            vp = cls.get_valency_profile(w, pos=pos)
            if p in vp.bbi_post_preps:
                return True
        return False

    @classmethod
    def get_governed_prepositions(cls, word: str, pos: Optional[str] = None) -> Set[str]:
        """Returns the set of bound/governed prepositions for `word` (noun, adjective, or verb).

        Projected from `ValencyProfile.post_head_preps(mode="recall")` (LDOCE + Oxford Collocations
        + BBI verbs/adjectives + rule map, with POS filtering and infinitive `to` stripped).
        """
        return cls.get_valency_profile(word, pos=pos).post_head_preps(mode="recall")

    @classmethod
    def _verb_has_intransitive_prep_pattern(cls, word: str, prep: str) -> bool:
        """Checks whether `word` (or its orthographic variants) has an attested LDOCE verb pattern
        where the verb is immediately followed by `prep` without an intervening object (`sb`/`sth`/`somebody`/`something`),
        e.g., `enrol in`, `participate in`, `graduate from`, `apply for`, `listen to`."""
        w = (word or "").strip().lower()
        p = (prep or "").strip().lower()
        if not w or not p:
            return False
        entry = cls.get_ldoce_entry(w) or cls.get_ldoce_entry(cls.lemma_of(w))
        if not entry:
            return False
        variants = set(cls.orthographic_variants(w)) | set(cls.orthographic_variants(cls.lemma_of(w)))
        for s in entry.get("senses", []):
            if s.get("pos") and cls._pos_code(s["pos"]) != "v":
                continue
            all_pats = list(s.get("patterns") or []) + [
                b.get("pattern", "") for b in (s.get("pattern_bundles") or []) if isinstance(b, dict)
            ]
            for pat in all_pats:
                if not pat or not isinstance(pat, str):
                    continue
                p_low = pat.strip().lower()
                if p == "to" and re.search(r"\bto\s+(?:do|be|have)\b", p_low):
                    continue
                for v_var in variants:
                    m = re.match(rf"^{re.escape(v_var)}\s+([a-z/]+)\b", p_low)
                    if m:
                        prep_cluster = [tok.strip() for tok in m.group(1).split("/") if tok.strip()]
                        if p in prep_cluster:
                            return True
        return False

    @classmethod
    def _verb_has_transitive_prep_pattern(cls, word: str, prep: str) -> bool:
        """Checks whether `word` (or its orthographic variants) has an attested LDOCE verb pattern
        where the verb takes an intervening object before `prep`, e.g. `charge sb (money) for sth`,
        `remind sb of sth`, `deprive sb of sth`, `rob sb of sth`, `congratulate sb on sth`."""
        w = (word or "").strip().lower()
        p = (prep or "").strip().lower()
        if not w or not p:
            return False
        entry = cls.get_ldoce_entry(w) or cls.get_ldoce_entry(cls.lemma_of(w))
        if not entry:
            return False
        variants = set(cls.orthographic_variants(w)) | set(cls.orthographic_variants(cls.lemma_of(w)))
        obj_pat = r"(?:sb|sth|somebody|something|someone|oneself)"
        for s in entry.get("senses", []):
            if s.get("pos") and cls._pos_code(s["pos"]) != "v":
                continue
            all_pats = list(s.get("patterns") or []) + [
                b.get("pattern", "") for b in (s.get("pattern_bundles") or []) if isinstance(b, dict)
            ]
            for pat in all_pats:
                if not pat or not isinstance(pat, str):
                    continue
                p_clean = re.sub(r"[\(\)]", " ", pat).strip().lower()
                if p == "to" and re.search(r"\bto\s+(?:do|be|have)\b", p_clean):
                    continue
                for v_var in variants:
                    if re.search(rf"\b{re.escape(v_var)}\s+(?:[^\n]+\s+)?{obj_pat}\b[^\n]*?\b{re.escape(p)}\b", p_clean):
                        return True
        return False

    @classmethod
    def _get_verb_qualia_scenario_peers(
        cls,
        target_word: str,
        definition: Optional[str] = None,
        quote: Optional[str] = None,
        context_anchor: Optional[str] = None,
        anchor_type: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Pustejovsky Generative Lexicon Qualia Scenario Verb Bridge:
        Extracts concrete scenario/institution/activity nouns from the target verb's definition
        and harvests co-scenario lifecycle verbs from `pedlex[noun]['verb_before']` that share the same
        domain scenario while exhibiting contrasting syntactic valency (e.g., `apply for`, `attend [obj]`,
        `graduate from`, `withdraw from` for `enroll in [school/university/course]`)."""
        t = (target_word or "").strip().lower()
        if not t:
            return {}
        def_text = (definition or "").strip()
        if not def_text:
            t_ent = cls.get_ldoce_entry(t) or cls.get_ldoce_entry(cls.lemma_of(t))
            if t_ent and t_ent.get("senses"):
                def_text = str(t_ent["senses"][0].get("definition") or "")
        if not def_text:
            return {}

        _meta_stop_nouns = {
            "something", "somebody", "someone", "person", "people", "thing", "things",
            "way", "time", "part", "place", "kind", "type", "form", "amount", "number",
            "state", "action", "process", "result", "effect", "use", "order", "group",
            "system", "area", "point", "level", "fact", "case", "situation", "problem",
            "information", "work", "life", "world", "day", "year", "man", "woman", "child",
        }
        _delexical_or_generic_verbs = {
            "have", "get", "make", "take", "give", "do", "be", "go", "come", "put", "set",
            "keep", "let", "start", "begin", "stop", "stay", "send", "offer", "provide",
            "run", "follow", "change", "alter", "shape", "decide", "determine", "influence",
            "steer", "pass", "fail", "teach", "hold", "miss", "train", "find", "use", "show",
            "bring", "move", "turn", "call", "try", "ask", "need", "feel", "become", "mean",
        }
        t_variants = set(cls.orthographic_variants(t)) | set(cls.orthographic_variants(cls.lemma_of(t)))
        scenario_nouns: List[str] = []
        for raw_tok in re.findall(r"[a-z]{4,}", def_text.lower()):
            lem_n = cls.lemma_of(raw_tok)
            for cand_n in (raw_tok, lem_n):
                if (
                    cand_n
                    and cand_n not in _meta_stop_nouns
                    and cand_n not in t_variants
                    and cls.is_exact_pedlex_headword(cand_n)
                    and cand_n not in scenario_nouns
                ):
                    n_ent = cls.get_ldoce_entry(cand_n)
                    if n_ent and cls._pos_code(n_ent.get("pos") or "") == "n":
                        scenario_nouns.append(cand_n)
        if not scenario_nouns:
            return {}

        anc_prep = (context_anchor or "").strip().lower() if anchor_type == "prep" else ""
        peers: Dict[str, Dict[str, Any]] = {}
        for n in scenario_nouns[:5]:
            vb_list = (cls.get_pedlex_collocations(n) or {}).get("verb_before", [])
            for raw_item in vb_list:
                if not isinstance(raw_item, str):
                    continue
                for chunk in [c.strip().lower() for c in raw_item.split("/") if c.strip()]:
                    if chunk.startswith(("something ", "somebody ", "someone ")):
                        continue
                    # 1. Prepositional frame: `V + prep + (det) + N` (e.g. `apply for a course`, `graduate from university`)
                    m_prep = re.match(
                        rf"^([a-z]{{4,}})\s+(for|from|to|with|at|on|in|into|of)\s+(?:a\s+|an\s+|the\s+|\(a\)\s+|\(your\)\s+)?{re.escape(n)}\b",
                        chunk,
                    )
                    if m_prep:
                        vh, vp = m_prep.group(1), m_prep.group(2)
                        if vh in t_variants or vh in _delexical_or_generic_verbs:
                            continue
                        if anc_prep and vp == anc_prep:
                            # Same preposition on the same scenario noun would risk a double-key collision
                            continue
                        info = peers.setdefault(
                            vh,
                            {"score": 0, "nouns": set(), "preps": set(), "transitive": False, "contrasting_prep": False},
                        )
                        if (n, "prep", vp) not in info["nouns"]:
                            info["nouns"].add((n, "prep", vp))
                            info["preps"].add(vp)
                            info["contrasting_prep"] = True
                            info["score"] += 4
                        continue

                    # 2. Direct transitive frame: `V + (det) + N` (e.g. `attend (a) school`, `attend a course`, `leave school`)
                    m_trans = re.match(
                        rf"^([a-z]{{4,}})\s+(?:a\s+|an\s+|the\s+|\(a\)\s+|\(your\)\s+)?{re.escape(n)}\b",
                        chunk,
                    )
                    if m_trans:
                        vh = m_trans.group(1)
                        if vh in t_variants or vh in _delexical_or_generic_verbs:
                            continue
                        if anc_prep and cls._verb_has_intransitive_prep_pattern(vh, anc_prep):
                            continue
                        info = peers.setdefault(
                            vh,
                            {"score": 0, "nouns": set(), "preps": set(), "transitive": False, "contrasting_prep": False},
                        )
                        if (n, "trans", "") not in info["nouns"]:
                            info["nouns"].add((n, "trans", ""))
                            info["transitive"] = True
                            info["score"] += 3
        return peers

    @classmethod
    def _is_attested_verb(cls, word: str) -> bool:
        """Determines whether `word` is attested as a genuine verb in WordNet or LDOCE."""
        w = (word or "").strip().lower()
        if not w:
            return False
        wn = cls.get_wordnet()
        if wn.words(w, pos="v"):
            return True
        w_lem = cls.lemma_of(w)
        if w_lem != w and wn.words(w_lem, pos="v"):
            return True
        entry = cls.get_ldoce_entry(w) or cls.get_ldoce_entry(w_lem)
        if entry and entry.get("pos") in ("verb", "v"):
            return True
        return False


    _ADJ_PREP_VALENCY_MAP: Dict[str, List[str]] = get_adj_prep_valency_map()
    _ACADEMIC_ADJ_FAMILIES: List[List[str]] = get_academic_adj_families()
    _REGISTER_BANNED_WORDS: Set[str] = get_register_banned_words()
    _ANCHOR_STOPWORDS: Set[str] = get_anchor_stopwords()
    _ADJUNCT_PREP_PAIRS: Set[Tuple[str, str]] = get_adjunct_prep_pairs()
    _TYPICAL_COMPLEMENT_PREPS: Set[str] = get_typical_complement_preps()

    @classmethod
    def classify_noun_ontology(cls, word: str, synsets: Optional[List[Any]] = None) -> Set[str]:
        """Classify a noun into canonical ontology categories via collective ontology + WordNet lexfiles."""
        w = (word or "").strip().lower()
        if not w:
            return set()
        w_lem = cls.lemma_of(w)
        cats: Set[str] = set()

        coll = get_collective_noun_ontology()
        for group in coll.get("human_role", []):
            if w in group or w_lem in group:
                cats.add("collective_agent")
        for group in coll.get("vessel_batch", []):
            if w in group or w_lem in group:
                cats.add("metonymic_container")

        rules = get_noun_taxonomy_exclusion()
        lf_map = rules.get("lexfile_to_category", {})
        syns = synsets
        if syns is None:
            wn = cls.get_wordnet()
            if wn:
                syns = (wn.synsets(w_lem, "n") or wn.synsets(w, "n"))[:2]
        for s in (syns or []):
            lf = s.lexfile() if hasattr(s, "lexfile") else ""
            if lf in lf_map:
                cats.add(lf_map[lf])
        return cats

    @classmethod
    def is_noun_ontology_compatible(
        cls,
        target: str,
        candidate: str,
        target_synsets: Optional[List[Any]] = None,
    ) -> bool:
        """Negative filter blocking category cross-over and metonymic drift for noun distractors."""
        t_raw = (target or "").strip().lower()
        c_raw = (candidate or "").strip().lower()
        if not t_raw or not c_raw or t_raw == c_raw:
            return True

        t = cls.lemma_of(t_raw)
        c = cls.lemma_of(c_raw)
        rules = get_noun_taxonomy_exclusion()
        metonymy_pairs = rules.get("metonymy_clash_pairs", {})
        if c_raw in metonymy_pairs.get(t, []) or c in metonymy_pairs.get(t, []):
            return False
        if c_raw in metonymy_pairs.get(t_raw, []) or c in metonymy_pairs.get(t_raw, []):
            return False
        if t_raw in metonymy_pairs.get(c, []) or t in metonymy_pairs.get(c, []):
            return False

        wn = cls.get_wordnet() if hasattr(cls, "get_wordnet") else None
        c_syns_wn: List[Any] = []
        if wn:
            t_syns_wn = target_synsets or wn.synsets(t_raw, "n")
            _raw_c_syns = wn.synsets(c_raw, "n")
            c_syns_wn = [
                s for s in _raw_c_syns
                if any(lm[:1].islower() for lm in (s.lemmas() or []))
            ] or _raw_c_syns
            t_lfs = {s.lexfile() for s in t_syns_wn if hasattr(s, "lexfile")}
            c_lfs = {s.lexfile() for s in c_syns_wn if hasattr(s, "lexfile")}
            # Sense-aligned representative synset: a distractor is read in the sense the slot invites
            # ('a ____ of wild geese' -> 'pack' as a group, not 'pack' as a quantity), but only among its
            # top-3 frequency-ranked senses so rare readings never rescue a cross-category candidate.
            if t_syns_wn and c_syns_wn and hasattr(t_syns_wn[0], "lexfile"):
                _t0 = t_syns_wn[0].lexfile()
                if c_syns_wn[0].lexfile() != _t0:
                    _aligned = next((s for s in c_syns_wn[1:3] if s.lexfile() == _t0), None)
                    if _aligned is not None:
                        c_syns_wn = [_aligned] + [s for s in c_syns_wn if s is not _aligned]
            if t_lfs and c_syns_wn:
                c0_lf = c_syns_wn[0].lexfile()
                t0_lf = t_syns_wn[0].lexfile() if t_syns_wn else ""
                if (t_lfs == {"noun.person"} or t0_lf == "noun.person") and c0_lf != "noun.person":
                    return False
                if "noun.person" not in t_lfs and (c_lfs == {"noun.person"} or c0_lf == "noun.person"):
                    return False
                if "noun.group" not in t_lfs and c0_lf == "noun.group":
                    return False
                if t_lfs == {"noun.group"} and c0_lf in {
                    "noun.artifact", "noun.location", "noun.body",
                    "noun.substance", "noun.object", "noun.food", "noun.plant",
                }:
                    return False
                _bio_lfs = {"noun.body", "noun.animal", "noun.plant"}
                if not (t_lfs & _bio_lfs) and c0_lf in _bio_lfs and not (c_lfs & t_lfs):
                    return False
                if "noun.time" not in t_lfs and c0_lf == "noun.time" and not (c_lfs & t_lfs):
                    return False

                _abstract_lfs = {
                    "noun.cognition", "noun.attribute", "noun.state", "noun.feeling",
                    "noun.motive", "noun.relation", "noun.act", "noun.process", "noun.phenomenon",
                }
                _physical_lfs = {
                    "noun.artifact", "noun.object", "noun.substance", "noun.food", "noun.location",
                }
                t_pure_abstract = bool(t0_lf in _abstract_lfs and not (t_lfs & _physical_lfs))
                t_pure_physical = bool(
                    t0_lf in _physical_lfs
                    and not any(s.lexfile() in _abstract_lfs for s in t_syns_wn[:2] if hasattr(s, "lexfile"))
                )
                if t_pure_abstract and c0_lf in _physical_lfs and not (c_lfs & _abstract_lfs):
                    return False
                if t_pure_physical and c0_lf in _abstract_lfs and not (c_lfs & _physical_lfs):
                    return False
                if (
                    t_pure_abstract
                    and c0_lf == "noun.communication"
                    and not (c_lfs & _abstract_lfs)
                    and hasattr(cls, "get_ldoce_entry")
                ):
                    c_ent_comm = cls.get_ldoce_entry(c_raw) or {}
                    c_senses_comm = [
                        sn for sn in (c_ent_comm.get("senses") or [])
                        if not sn.get("pos") or cls._pos_code(sn.get("pos")) == "n"
                    ] or (c_ent_comm.get("senses") or [])
                    if c_senses_comm:
                        c0_def = str(c_senses_comm[0].get("definition") or "").strip().lower()
                        if re.match(
                            r"^(?:a|an)\s+(?:(?:small|large|flat|thin|printed|official|written|long|short)\s+)*"
                            r"(?:sheet|piece|length|page|strip|card|copy|book|booklet|paper|machine|device|tool|object|container)\b",
                            c0_def,
                        ):
                            return False

                def _is_discipline_syn(syn) -> bool:
                    if not hasattr(syn, "hypernym_paths"):
                        return False
                    for path in syn.hypernym_paths():
                        for h in path:
                            for lm in (h.lemmas() or []):
                                if str(lm).lower().replace("_", " ") in ("discipline", "knowledge domain"):
                                    return True
                    return False

                t_is_disc = any(_is_discipline_syn(s) for s in t_syns_wn[:2])
                c0_is_disc = _is_discipline_syn(c_syns_wn[0])
                if not t_is_disc and c0_is_disc:
                    return False
                if (
                    t_syns_wn
                    and _is_discipline_syn(t_syns_wn[0])
                    and not any(_is_discipline_syn(s) for s in c_syns_wn[:2])
                ):
                    return False

        if not t_raw.endswith("s") and c_raw.endswith("s") and hasattr(cls, "get_ldoce_entry"):
            c_ent_n = cls.get_ldoce_entry(c_raw) or {}
            c_senses_n = [
                sn for sn in (c_ent_n.get("senses") or [])
                if not sn.get("pos") or cls._pos_code(sn.get("pos")) == "n"
            ] or (c_ent_n.get("senses") or [])
            if c_senses_n:
                g0_low = str(c_senses_n[0].get("grammar") or "").lower()
                if "plural" in g0_low and "countable" not in re.sub(r"\buncountable\b", "", g0_low):
                    return False

        t_cats = cls.classify_noun_ontology(t_raw, synsets=target_synsets)
        c_cats = cls.classify_noun_ontology(c_raw, synsets=c_syns_wn[:1] if c_syns_wn else None)
        c_cats_top2 = cls.classify_noun_ontology(c_raw, synsets=c_syns_wn[:2] if c_syns_wn else None)
        if not t_cats or not c_cats:
            return True
        if "role_agent" not in t_cats and "role_agent" in c_cats:
            return False
        if "concrete_object" not in t_cats and "concrete_object" in c_cats_top2:
            return False
        if "facility_place" not in t_cats and "facility_place" in c_cats_top2:
            return False
        if t_cats & c_cats:
            return True

        forbidden_map = rules.get("forbidden_categories", {})
        forbidden_for_t: Set[str] = set()
        for tc in t_cats:
            forbidden_for_t.update(forbidden_map.get(tc, []))
        if forbidden_for_t and all(cc in forbidden_for_t for cc in c_cats):
            return False
        return True

    @classmethod
    def get_preset_noun_peers(cls, word: str) -> List[Tuple[str, str]]:
        """Return declarative Latin-root and concrete-sibling noun peers for `word`."""
        w_low = (word or "").strip().lower()
        if not w_low:
            return []
        w_lem = (cls.lemma_of(w_low) or w_low).strip().lower()
        lookup_keys = {w_low, w_lem}
        rules = get_noun_taxonomy_exclusion()
        out: List[Tuple[str, str]] = []
        seen: Set[str] = set(lookup_keys)
        for cluster in rules.get("noun_latin_root_clusters", []):
            low_cluster = [str(x).strip().lower() for x in cluster if str(x).strip()]
            if any(k in low_cluster for k in lookup_keys):
                for p in low_cluster:
                    if p not in seen:
                        seen.add(p)
                        out.append((p, "noun_latin_root"))
        for cluster in rules.get("concrete_sibling_clusters", []):
            low_cluster = [str(x).strip().lower() for x in cluster if str(x).strip()]
            if any(k in low_cluster for k in lookup_keys):
                for p in low_cluster:
                    if p not in seen:
                        seen.add(p)
                        out.append((p, "noun_taxonomy_sibling"))
        return out

    @classmethod
    def is_verb_ontology_compatible(
        cls,
        target: str,
        candidate: str,
        target_synsets: Optional[List[Any]] = None,
    ) -> bool:
        """
        Negative filter blocking category cross-over and domain clash for verb distractors.
        Uses WordNet verb lexicographer files (supersenses e.g. 'verb.communication', 'verb.change')
        and Oxford Topics semantic fields to prevent cross-domain drift
        (e.g. blocking cooking 'fried' for environmental/policy 'warned').
        """
        t_raw = (target or "").strip().lower()
        c_raw = (candidate or "").strip().lower()
        if not t_raw or not c_raw or t_raw == c_raw:
            return True

        t = cls.lemma_of(t_raw) or t_raw
        c = cls.lemma_of(c_raw) or c_raw
        if t == c:
            return True

        # 1. WordNet supersense (lexfile) compatibility check
        t_supersenses: Set[str] = set()
        if target_synsets:
            for s in target_synsets:
                try:
                    lf = s.lexfile()
                    if lf and "verb" in lf:
                        t_supersenses.add(lf)
                except Exception:
                    pass
        if not t_supersenses:
            t_supersenses = {
                lf for lf in cls.get_wordnet_supersenses(t, pos="v")
                if "verb" in lf
            }

        c_supersenses = {
            lf for lf in cls.get_wordnet_supersenses(c, pos="v")
            if "verb" in lf
        }

        # If both words have identified verb supersenses:
        if t_supersenses and c_supersenses:
            _SENSITIVE_VERB_DOMAINS = {
                "verb.communication",
                "verb.consumption",
                "verb.weather",
                "verb.body",
            }
            if t_supersenses & _SENSITIVE_VERB_DOMAINS:
                if not (t_supersenses & c_supersenses):
                    return False
            elif not (t_supersenses & c_supersenses):
                if cls._ensure_ldoce_conn() and cls._ldoce_table_exists("pedlex_oxford_topics"):
                    cur = cls._ldoce_conn.execute(
                        """
                        SELECT count(*)
                        FROM pedlex_oxford_topics t1
                        JOIN pedlex_oxford_topics t2
                          ON t1.topic_slug = t2.topic_slug AND t1.pos = t2.pos
                        WHERE t1.word = ? AND t2.word = ? AND t1.pos = 'verb'
                        """,
                        (t, c),
                    )
                    shared_topics = cur.fetchone()[0]
                    if not shared_topics:
                        return False

        # 2. Check Oxford Topics cross-domain clash (e.g. cooking vs suggestions/advice)
        if cls._ensure_ldoce_conn() and cls._ldoce_table_exists("pedlex_oxford_topics"):
            cur = cls._ldoce_conn.execute(
                "SELECT DISTINCT topic_slug FROM pedlex_oxford_topics WHERE word = ? AND pos = 'verb'",
                (t,),
            )
            t_topics = {r[0] for r in cur.fetchall()}
            if t_topics:
                cur = cls._ldoce_conn.execute(
                    "SELECT DISTINCT topic_slug FROM pedlex_oxford_topics WHERE word = ? AND pos = 'verb'",
                    (c,),
                )
                c_topics = {r[0] for r in cur.fetchall()}
                if c_topics:
                    if (
                        ("suggestions-and-advice" in t_topics or "opinion-and-argument" in t_topics)
                        and "cooking-and-eating" in c_topics
                    ):
                        return False

        return True

    @classmethod
    def classify_adj_gradability(cls, adj: str) -> Optional[str]:
        """Classify an adjective as 'extreme' or 'scalar' via static rules and PedLex adverb collocations."""
        a = (adj or "").strip().lower()
        if not a:
            return None
        rules = get_gradability_rules()
        if a in set(rules.get("extreme_limit_adjectives", [])):
            return "extreme"
        if a in set(rules.get("gradable_scalar_adjectives", [])):
            return "scalar"

        ped_coll = cls.get_pedlex_collocations(a) or {}
        advs = {str(x).strip().lower() for x in ped_coll.get("adv", []) if isinstance(x, str)}
        totality_advs = set(rules.get("totality_degree_adverbs", []))
        scalar_markers = {"very", "fairly", "slightly"}
        if advs & totality_advs and not (advs & scalar_markers):
            return "extreme"
        if cls.get_word_gram_profile(a, pos="adj").get("non_gradable"):
            return "extreme"
        return None


    @classmethod
    def evaluate_syntactic_slot_clash(
        cls,
        target: str,
        candidate: str,
        anchor: Optional[str] = None,
        anchor_type: Optional[str] = None,
        pos: Optional[str] = None,
        quote: Optional[str] = None
    ) -> Tuple[bool, str]:
        """Determines whether `candidate` is grammatically barred from occupying `target`'s syntactic slot in `quote`/`anchor_type`.
        
        Returns `(has_clash, reason)` where `has_clash == True` guarantees that `candidate` is syntactically ruled out
        (making it a high-discrimination single-fit distractor and immune to synonym double-key collisions).
        """
        t = (target or "").strip().lower()
        c = (candidate or "").strip().lower()
        if not t or not c or t == c:
            return False, ""

        c_prof = cls.get_word_gram_profile(c, pos=pos)
        t_prof = cls.get_word_gram_profile(t, pos=pos)
        # Also check if `t`'s own THESAURUS box explicitly constrains `c` under the shared synonym sense
        # (e.g. `extra` THESAURUS box labels `spare [only before noun]`, `complete` THESAURUS box labels `done [not before noun]`)
        t_entry = cls.get_ldoce_entry(t)
        if t_entry:
            t_self_countable = any(
                (th.get("word") or "").strip().lower() == t
                and "countable" in str(th.get("grammar") or "").lower()
                and "uncountable" not in str(th.get("grammar") or "").lower()
                for th in (t_entry.get("thesaurus") or [])
            )
            for th in t_entry.get("thesaurus") or []:
                if (th.get("word") or "").strip().lower() == c and th.get("grammar"):
                    th_g = str(th["grammar"]).lower()
                    if "only before noun" in th_g:
                        c_prof["only_before_noun"] = True
                    if "not before noun" in th_g or "never before noun" in th_g:
                        c_prof["not_before_noun"] = True
                    if "uncountable" in th_g and not re.search(r"\bcountable\b", th_g):
                        c_prof["pure_uncountable"] = True
                        if t_self_countable:
                            t_prof["pure_countable"] = True
        pos_norm = (pos or "").strip().lower()
        wn_pos = "r" if pos_norm in ("r", "adv", "adverb") else (
            "a" if pos_norm.startswith("a") or pos_norm == "j" else (
                "n" if pos_norm.startswith("n") else (
                    "v" if pos_norm.startswith("v") else ""
                )
            )
        )

        # Inspect quote via spaCy if provided
        is_attr_adj_slot = anchor_type == "modified_noun"
        is_pred_adj_slot = bool(wn_pos == "a" and (anchor_type in ("prep", "to_inf", "that_clause") or (anchor and not is_attr_adj_slot)))
        has_count_det_or_plural = False
        is_passive_verb_slot = False
        has_direct_obj_slot = anchor_type in ("object", "sb_to_do")
        active_verb_frame = anchor_type if anchor_type in ("to_inf", "gerund", "that_clause", "sb_to_do") else None
        extracted_gov_prep: Optional[str] = None
        is_to_inf_slot = anchor_type in ("to_inf", "shell_to_do")
        is_to_prep_slot = bool(anchor_type == "prep" and (anchor or "").strip().lower() == "to")

        if not is_to_inf_slot and not is_to_prep_slot and anchor:
            anc_str = anchor.strip().lower()
            if anc_str.startswith("to "):
                anc_doc = cls.get_spacy()(anc_str)
                if len(anc_doc) >= 2:
                    anc_nxt = anc_doc[1]
                    if anc_nxt.pos_ == "ADV" and len(anc_doc) >= 3:
                        anc_nxt = anc_doc[2]
                    if anc_nxt.tag_ == "VBG" or anc_nxt.pos_ in ("NOUN", "PROPN", "PRON", "DET") or anc_nxt.text.lower() in ("the", "a", "an", "his", "her", "their", "our", "its", "this", "that", "these", "those"):
                        is_to_prep_slot = True
                    elif anc_nxt.tag_ == "VB" or (anc_nxt.pos_ in ("VERB", "AUX") and anc_nxt.tag_ not in ("VBG", "VBN", "VBD", "VBZ")):
                        if cls._is_attested_verb(anc_nxt.lemma_) or cls._is_attested_verb(anc_nxt.text):
                            is_to_inf_slot = True
                        else:
                            is_to_prep_slot = True
                    elif not cls._is_attested_verb(anc_nxt.lemma_) and not cls._is_attested_verb(anc_nxt.text):
                        is_to_prep_slot = True

        if quote and anchor and anchor_type in ("prep", "to_inf", "that_clause", "sb_to_do"):
            if not re.search(rf"\b{re.escape(anchor.lower())}\b", quote.lower()):
                quote = None

        if quote:
            # If quote is a cloze stem with a blank (e.g. '____'), restore target word so spaCy dependency tree parses authentically
            parse_quote = re.sub(r'_{2,}', t, quote) if re.search(r'_{2,}', quote) else quote
            nlp = cls.get_spacy()
            q_doc = nlp(parse_quote)
            for tok in q_doc:
                if cls.form_matches(tok.lemma_.lower(), t) or cls.form_matches(tok.text.lower(), t) or re.match(r"^_{2,}$", tok.text):
                    # Check for to + inf or to + gerund/noun
                    if tok.i + 1 < len(q_doc) and q_doc[tok.i + 1].text.lower() == "to":
                        if tok.i + 2 < len(q_doc):
                            nxt = q_doc[tok.i + 2]
                            if nxt.pos_ == "ADV" and tok.i + 3 < len(q_doc):
                                nxt = q_doc[tok.i + 3]
                            if nxt.tag_ == "VBG" or nxt.pos_ in ("NOUN", "PROPN", "PRON", "DET") or nxt.text.lower() in ("the", "a", "an", "his", "her", "their", "our", "its", "this", "that", "these", "those"):
                                is_to_prep_slot = True
                            elif nxt.tag_ == "VB" or (nxt.pos_ in ("VERB", "AUX") and nxt.tag_ not in ("VBG", "VBN", "VBD", "VBZ")):
                                if cls._is_attested_verb(nxt.lemma_) or cls._is_attested_verb(nxt.text):
                                    is_to_inf_slot = True
                                else:
                                    is_to_prep_slot = True
                            elif not cls._is_attested_verb(nxt.lemma_) and not cls._is_attested_verb(nxt.text):
                                is_to_prep_slot = True
                    # Check for directly right-adjacent preposition or prep child
                    if tok.i + 1 < len(q_doc):
                        next_tok = q_doc[tok.i + 1]
                        if next_tok.text.lower() in cls._STANDARD_PREPOSITIONS and next_tok.pos_ in ("ADP", "SCONJ"):
                            extracted_gov_prep = next_tok.text.lower()
                    if not extracted_gov_prep:
                        for ch in tok.children:
                            if ch.dep_ == "prep" and ch.text.lower() in cls._STANDARD_PREPOSITIONS and ch.i > tok.i:
                                extracted_gov_prep = ch.text.lower()
                                break
                    if wn_pos == "a" or tok.pos_ == "ADJ":
                        if tok.dep_ in ("amod", "compound", "nmod") or (tok.head and tok.head.pos_ in ("NOUN", "PROPN") and tok.i < tok.head.i):
                            is_attr_adj_slot = True
                        elif tok.dep_ in ("acomp", "oprd", "attr", "advcl") or (
                            tok.dep_ == "ROOT" and any(ch.dep_ in ("cop", "aux", "nsubj", "nsubjpass") for ch in tok.children)
                        ):
                            is_pred_adj_slot = True
                    elif wn_pos == "n" or tok.pos_ == "NOUN":
                        if tok.tag_ == "NNS" or any(
                            ch.dep_ in ("det", "nummod")
                            and ch.lemma_.lower() in ("a", "an", "one", "two", "three", "many", "few", "several", "each", "every", "another", "both")
                            for ch in tok.children
                        ):
                            has_count_det_or_plural = True
                    elif wn_pos == "v" or tok.pos_ == "VERB":
                        if any(ch.dep_ in ("auxpass", "aux:pass", "nsubjpass", "nsubj:pass") for ch in tok.children):
                            is_passive_verb_slot = True
                        if any(ch.dep_ in ("dobj", "obj") for ch in tok.children):
                            # When the quiz slot is an intransitive prepositional frame (`... ____ <prep>`)
                            # derived from an ambitransitive verb whose original passage quote had an object
                            # (e.g., passage: "Sue enrolled her kids in a nearby public school." vs quiz slot: "... ____ in"),
                            # do not mark the slot as having a direct object.
                            if not (
                                anchor_type == "prep"
                                and anchor
                                and not re.search(r"_{2,}", quote or "")
                                and cls._verb_has_intransitive_prep_pattern(t, anchor.strip().lower())
                            ):
                                has_direct_obj_slot = True
                        if not active_verb_frame:
                            if any(ch.dep_ in ("dobj", "obj") for ch in tok.children) and any(
                                ch.dep_ == "xcomp" and any(gc.lemma_.lower() == "to" for gc in ch.children)
                                for ch in tok.children
                            ):
                                active_verb_frame = "sb_to_do"
                            elif any(
                                ch.dep_ in ("ccomp", "xcomp")
                                and any(gc.dep_ in ("nsubj", "dobj", "obj") for gc in ch.children)
                                and any(gc.lemma_.lower() == "to" for gc in ch.children)
                                for ch in tok.children
                            ):
                                active_verb_frame = "sb_to_do"
                    break

        # 1. Adjective positional slot clash ([only before noun] vs predicative; [not before noun] vs attributive)
        if wn_pos == "a" or (not wn_pos and (c_prof["only_before_noun"] or c_prof["not_before_noun"])):
            if is_pred_adj_slot and c_prof["only_before_noun"] and not t_prof["only_before_noun"]:
                return True, "adj_only_before_noun_in_predicative_slot"
            if is_attr_adj_slot and c_prof["not_before_noun"] and not t_prof["not_before_noun"]:
                return True, "adj_not_before_noun_in_attributive_slot"
            if (
                is_pred_adj_slot
                and anchor_type not in ("prep", "to_inf", "that_clause")
                and not extracted_gov_prep
                and not is_to_inf_slot
                and not is_to_prep_slot
            ):
                c_vp_adj = cls.get_valency_profile(c, pos="adjective")
                t_vp_adj = cls.get_valency_profile(t, pos="adjective")
                if (
                    c_vp_adj.has_comp_pattern("cannot_stand_alone")
                    and not t_vp_adj.has_comp_pattern("cannot_stand_alone")
                ):
                    c_ldoce = cls.get_ldoce_entry(c)
                    c_adj_senses = [
                        s for s in (c_ldoce.get("senses", []) if c_ldoce else [])
                        if "adj" in str(s.get("pos") or c_ldoce.get("pos") or "").lower()
                    ]
                    if len(c_adj_senses) <= 1:
                        return True, "adj_cannot_stand_alone_in_bare_predicative_slot"

        # 2. Noun countability clash (pure [uncountable] in countable determiner/plural slot, or pure [countable] singular in uncountable slot)
        if (wn_pos == "n" or not wn_pos) and (
            has_count_det_or_plural or cls.is_morphological_plural_noun(t, prof=t_prof)
        ):
            if c_prof["pure_uncountable"] and not t_prof["pure_uncountable"]:
                return True, "uncountable_noun_in_countable_slot"
        if (
            (wn_pos == "n" or not wn_pos)
            and t_prof.get("pure_uncountable")
            and not has_count_det_or_plural
            and c_prof.get("pure_countable")
            and not c_prof.get("pure_uncountable")
            and not c.endswith("s")
        ):
            return True, "countable_singular_noun_in_uncountable_slot"

        # 3. Verb transitivity / passive / forbidden complement frame clash
        if wn_pos == "v" or not wn_pos:
            if is_passive_verb_slot and (c_prof["no_passive"] or c_prof["pure_intransitive"]):
                return True, "no_passive_or_intransitive_in_passive_slot"
            if has_direct_obj_slot and c_prof["pure_intransitive"] and not t_prof["pure_intransitive"]:
                return True, "intransitive_verb_in_transitive_object_slot"
            if active_verb_frame and (
                active_verb_frame in c_prof["forbidden_frames"]
                or (active_verb_frame == "sb_to_do" and "V_sb_to_do" in c_prof["forbidden_frames"])
                or (active_verb_frame == "to_inf" and "V_to_do" in c_prof["forbidden_frames"])
            ):
                return True, f"forbidden_frame_{active_verb_frame}"
            if active_verb_frame in ("gerund", "to_inf"):
                c_vc = cls.get_valency_profile(c, pos="verb").verb_codes
                t_vc = cls.get_valency_profile(t, pos="verb").verb_codes
                if c_vc:
                    if active_verb_frame == "gerund" and "E" in c_vc and not ({"G", "K"} & c_vc) and (not t_vc or ({"G", "K"} & t_vc)):
                        return True, "bbi_gerund_vs_infinitive_clash"
                    if active_verb_frame == "to_inf" and ({"G", "K"} & c_vc) and not ({"E", "H"} & c_vc) and (not t_vc or ({"E", "H"} & t_vc)):
                        return True, "bbi_infinitive_vs_gerund_clash"

        # 4. Aspectual Duration / Modifier Clash (e.g. quick/brief vs stare/gaze; prolonged/steady vs glance)
        _INSTANTANEOUS_MODS = {"quick", "brief", "fleeting", "hasty", "momentary", "swift", "passing", "instant", "rapid"}
        _DURATIVE_MODS = {"prolonged", "steady", "fixed", "continuous", "sustained", "unwavering", "unblinking", "endless", "long"}

        is_instant_slot = bool(anchor and anchor.lower() in _INSTANTANEOUS_MODS)
        is_durative_slot = bool(anchor and anchor.lower() in _DURATIVE_MODS)

        if quote and not (is_instant_slot or is_durative_slot):
            nlp = cls.get_spacy()
            q_doc = nlp(quote)
            for tok in q_doc:
                if cls.form_matches(tok.lemma_.lower(), t) or cls.form_matches(tok.text.lower(), t):
                    for ch in tok.children:
                        ch_lem = ch.lemma_.lower()
                        if ch_lem in _INSTANTANEOUS_MODS:
                            is_instant_slot = True
                        elif ch_lem in _DURATIVE_MODS:
                            is_durative_slot = True
                    if tok.head and not cls.form_matches(tok.head.lemma_.lower(), t):
                        head_lem = tok.head.lemma_.lower()
                        if head_lem in _INSTANTANEOUS_MODS:
                            is_instant_slot = True
                        elif head_lem in _DURATIVE_MODS:
                            is_durative_slot = True
                    break

        c_ent = cls.get_ldoce_entry(c) or {}
        c_senses = c_ent.get("senses", [])
        c_defs = " ".join(str(s.get("definition", "")).lower() for s in c_senses)

        if is_instant_slot:
            has_durative_def = any(
                cue in c_defs
                for cue in [
                    "for a long time", "fixedly", "steadily", "without moving your eyes",
                    "long-lasting", "giving it all your attention"
                ]
            )
            has_quick_def = any(
                cue in c_defs
                for cue in ["quick", "quickly", "a short time", "brief", "sudden", "suddenly", "for a moment"]
            )
            if has_durative_def and not has_quick_def:
                return True, "durative_candidate_in_instantaneous_aspect_slot"

        if is_durative_slot:
            has_quick_def = any(
                cue in c_defs
                for cue in ["quick", "quickly", "a short time", "brief", "sudden", "suddenly", "for a moment"]
            )
            has_durative_def = any(
                cue in c_defs
                for cue in [
                    "for a long time", "fixedly", "steadily", "without moving your eyes",
                    "long-lasting"
                ]
            )
            if has_quick_def and not has_durative_def:
                return True, "instantaneous_candidate_in_durative_aspect_slot"

        # 5. Bound Degree / Intensifier Collocation Clash (e.g. sound asleep vs sound *sleepy/*awake; wide awake vs wide *asleep)
        _BOUND_INTENSIFIERS = {"sound", "wide", "fast", "bitterly", "highly", "gravely", "utterly", "dead"}
        norm_anc = (anchor or "").strip().lower()
        if not norm_anc and quote:
            q_low = quote.lower()
            for bi in _BOUND_INTENSIFIERS:
                if re.search(rf"\b{re.escape(bi)}\s+{re.escape(t)}\b", q_low):
                    norm_anc = bi
                    break

        if norm_anc in _BOUND_INTENSIFIERS:
            t_bound = cls.lookup_ldoce_phrase(f"{norm_anc} {t}")
            c_bound = cls.lookup_ldoce_phrase(f"{norm_anc} {c}")
            if t_bound and not c_bound:
                return True, "unattested_bound_degree_collocation_clash"

        # 5b. Gradability Degree Adverb <-> Adjective Clash (Quirk & Paradis)
        grad_rules = get_gradability_rules()
        scalar_advs = set(grad_rules.get("scalar_degree_adverbs", []))
        totality_advs = set(grad_rules.get("totality_degree_adverbs", []))
        all_polar_advs = scalar_advs | totality_advs

        if wn_pos == "r" or pos_norm.startswith("adv") or t in all_polar_advs:
            mod_adj = (anchor or "").strip().lower()
            if not mod_adj and quote:
                m_adj = re.search(rf"(?:\b{re.escape(t)}\b|_{{2,}})\s+([a-z]{{3,}})\b", quote.lower())
                if m_adj:
                    mod_adj = m_adj.group(1)
            if mod_adj:
                mod_grad = cls.classify_adj_gradability(mod_adj)
                if mod_grad == "extreme" and t in totality_advs and c in scalar_advs:
                    return True, "scalar_adverb_in_extreme_adj_slot"
                if mod_grad == "scalar" and t in scalar_advs and c in totality_advs:
                    return True, "totality_adverb_in_scalar_adj_slot"
        elif wn_pos == "a":
            deg_adv = (anchor or "").strip().lower() if (anchor or "").strip().lower() in all_polar_advs else ""
            if not deg_adv and quote:
                m_adv = re.search(rf"\b([a-z]{{3,}})\s+(?:{re.escape(t)}|_{{2,}})\b", quote.lower())
                if m_adv and m_adv.group(1) in all_polar_advs:
                    deg_adv = m_adv.group(1)
            if deg_adv:
                c_grad = cls.classify_adj_gradability(c)
                t_grad = cls.classify_adj_gradability(t)
                if deg_adv in totality_advs and t_grad == "extreme" and c_grad == "scalar":
                    return True, "scalar_adj_in_totality_adverb_slot"
                if deg_adv in scalar_advs and c_prof.get("non_gradable") and not t_prof.get("non_gradable"):
                    return True, "non_gradable_adj_in_scalar_adverb_slot"
                if deg_adv in scalar_advs and t_grad == "scalar" and c_grad == "extreme":
                    return True, "extreme_adj_in_scalar_adverb_slot"

        # 6. Bound Prepositional Government Clash (e.g. insight into vs overview of / description of; allergic to vs aware of)
        gov_prep = None
        if anchor_type == "prep" and anchor:
            clean_anc_p = anchor.strip().lower()
            if clean_anc_p in cls._STANDARD_PREPOSITIONS:
                gov_prep = clean_anc_p
        if not gov_prep and extracted_gov_prep and anchor_type in (None, "", "prep"):
            gov_prep = extracted_gov_prep

        if gov_prep and (wn_pos in ("n", "a") or pos_norm in ("n", "noun", "a", "adj", "adjective")):
            # Quirk/Biber Invariant: 'of' postmodification is universally permissible for English nouns
            # (genitive/partitive/appositive; e.g. 'increase of 10%', 'destruction of the city');
            # lack of an explicit LDOCE [+of] code on a noun never constitutes a prepositional government clash.
            # Similarly, agentive 'by' is universally permissible for participial -ed adjectives ('fascinated by', 'interested by').
            if gov_prep == "of" and (wn_pos == "n" or pos_norm in ("n", "noun")):
                pass
            elif (
                (wn_pos == "n" or pos_norm in ("n", "noun"))
                and not cls._has_post_head_governed_prep(t, gov_prep, pos=pos)
            ):
                pass
            elif gov_prep == "by" and (wn_pos == "a" or pos_norm in ("a", "adj", "adjective")) and c.endswith("ed"):
                pass
            elif (
                (wn_pos == "a" or pos_norm in ("a", "adj", "adjective"))
                and gov_prep not in cls.get_governed_prepositions(t, pos=pos)
                and not cls.lookup_ldoce_phrase(f"{t} {gov_prep}")
            ):
                pass
            else:
                c_preps = cls.get_governed_prepositions(c, pos=pos)
                if c_preps and gov_prep not in c_preps:
                    if not cls.lookup_ldoce_phrase(f"{c} {gov_prep}"):
                        return True, "unattested_prepositional_government_clash"
        elif (
            gov_prep
            and (wn_pos == "v" or pos_norm in ("v", "verb"))
            and anchor_type == "prep"
            and not has_direct_obj_slot
            and cls._verb_has_intransitive_prep_pattern(t, gov_prep)
        ):
            c_preps = cls.get_governed_prepositions(c, pos="verb")
            if gov_prep not in c_preps and not cls.lookup_ldoce_phrase(f"{c} {gov_prep}") and not cls._verb_has_intransitive_prep_pattern(c, gov_prep):
                qualia_peers = cls._get_verb_qualia_scenario_peers(
                    t,
                    quote=quote,
                    context_anchor=gov_prep,
                    anchor_type="prep",
                )
                if c_preps or (
                    c in qualia_peers and (
                        qualia_peers[c].get("contrasting_prep") or qualia_peers[c].get("transitive")
                    )
                ):
                    return True, "unattested_prepositional_government_clash"

        # 7. Subcategorization Frame Clash: to + infinitive vs to + gerund/preposition
        if is_to_inf_slot or is_to_prep_slot:
            c_inf, c_prep = cls.get_word_to_complement_profile(c, pos=pos)
            if is_to_inf_slot and c_prep and not c_inf:
                return True, "incompatible_to_infinitive_subcat_clash"
            if is_to_prep_slot and c_inf and not c_prep:
                return True, "incompatible_to_gerund_subcat_clash"

        # 8. Fronted Negative Inversion Slot & Correlative Clash
        # In a fronted inversion slot (Aux + Subj inversion), candidates must be valid negative/restrictive
        # inversion triggers. Non-inverting adverbs (*often, *steadily, *completely) are hard-clashing ungrammatical giveaways.
        # Furthermore, correlative pairs must match:
        # - 'no sooner' requires 'than' (clashes with 'when' / 'before')
        # - 'hardly', 'scarcely', 'barely' require 'when' / 'before' (clash with 'than')
        # - 'seldom', 'rarely', 'little' are aspectually incompatible with point-in-time 'when' / 'before'
        is_fronted_inv_slot = cls.is_fronted_inversion_context(
            quote=quote, anchor=anchor, anchor_type=anchor_type, target=t
        )
        if is_fronted_inv_slot:
            if c not in cls._ALL_NEGATIVE_INVERSION_TRIGGERS:
                return True, "non_inverting_candidate_in_fronted_inversion_slot"
            if quote:
                q_has_than = bool(re.search(r"\bthan\b", quote, re.IGNORECASE))
                q_has_when_before = bool(re.search(r"\b(?:when|before)\b", quote, re.IGNORECASE))
                if q_has_than:
                    if c in ("hardly", "scarcely", "barely", "seldom", "rarely", "little"):
                        return True, "correlative_than_mismatch_in_inversion_slot"
                if q_has_when_before:
                    if c == "no sooner":
                        return True, "correlative_when_mismatch_in_inversion_slot"
                    if c in ("seldom", "rarely", "little"):
                        return True, "aspectual_when_mismatch_in_inversion_slot"

        return False, ""

    @classmethod
    def evaluate_distractor_by_construct(
        cls,
        target: str,
        candidate: str,
        slot_context: Optional[Dict[str, Any]] = None,
        construct_mode: str = "semantic_meaning",
    ) -> Tuple[bool, str]:
        """Dual-Construct Valency Gate over `evaluate_syntactic_slot_clash()`.

        - `semantic_meaning`: enforces syntactic isomorphism to prevent test-wiseness giveaways;
          rejects any syntactic clash.
        - `valency_collocation`: admits near-synonyms iff `evaluate_syntactic_slot_clash()` detects
          a genuine high-confusion valency/word-order clash while barring low-level giveaway clashes.
        """
        ctx = slot_context or {}
        has_clash, clash_reason = cls.evaluate_syntactic_slot_clash(
            target,
            candidate,
            anchor=ctx.get("anchor"),
            anchor_type=ctx.get("anchor_type"),
            pos=ctx.get("pos"),
            quote=ctx.get("quote"),
        )
        if construct_mode == "semantic_meaning":
            if has_clash:
                return False, f"reject_semantic_giveaway:{clash_reason}"
            return True, "admitted_semantic_isomorphic"

        if has_clash and clash_reason in cls._LOW_LEVEL_GIVEAWAY_CLASHES:
            return False, f"reject_low_level_giveaway:{clash_reason}"
        if has_clash:
            return True, f"admitted_valency_clash:{clash_reason}"
        return False, "reject_valency_double_key_risk"


@functools.lru_cache(maxsize=4096)
def _cached_is_ditransitive_prep_verb(cls: Any, v_low: str, p_low: str, pedlex_on: bool) -> bool:
    if pedlex_on:
        obj_pat = re.compile(
            rf"\b{re.escape(v_low)}\s+(?:sb|sth|somebody|something|sb/sth|oneself|yourself)\s+{re.escape(p_low)}\b"
        )
        for key in (v_low, f"{v_low}_1", f"{v_low}_2", f"{v_low}_3"):
            ent = cls.get_ldoce_entry(key)
            if not ent:
                if key == v_low:
                    continue
                break
            if "verb" not in str(ent.get("pos") or "").lower():
                continue
            for s in (ent.get("senses") or []):
                for item in (s.get("patterns") or []) + (s.get("gramexa") or []):
                    p_str = (
                        str(item.get("pattern") if isinstance(item, dict) else item).lower().strip()
                    )
                    if obj_pat.search(p_str):
                        return True
        if p_low in cls.get_valency_profile(v_low, pos="verb").tr_prep_patterns:
            return True
        return False
    return (
        p_low in cls.get_verb_prep_patterns(v_low)
        and cls._verb_takes_object(v_low)
    )


@functools.lru_cache(maxsize=4096)
def _cached_is_human_noun(cls: Any, w_low: str, include_groups: bool) -> bool:
    wn = cls.get_wordnet()
    if not wn:
        return False
    syns = wn.synsets(w_low, pos="n")
    if not syns:
        return False
    for idx, s in enumerate(syns[:2]):
        lf = getattr(s, "lexfile", lambda: "")()
        if lf == "noun.person":
            return True
        if include_groups and idx == 0 and lf == "noun.group":
            for h in s.closure("hypernym"):
                if set(h.lemmas()) & {"social group", "organization", "people", "gathering"}:
                    return True
    return False


@functools.lru_cache(maxsize=4096)
def _cached_is_stative_participle(cls: Any, wf_low: str, lem_low: str, pedlex_on: bool) -> bool:
    if wf_low in ("used",):
        return False
    if wf_low in ("done", "located", "equipped"):
        return True
    if pedlex_on:
        ent = cls.get_ldoce_entry(wf_low) or {}
        if "adj" in str(ent.get("pos") or "").lower():
            senses = ent.get("senses") or []
            s0 = senses[0] if senses and isinstance(senses[0], dict) else {}
            s0_gram = str(s0.get("grammar") or "").lower()
            if "only before noun" not in s0_gram:
                has_bound_prep_pat = any(
                    re.search(rf"\b{re.escape(wf_low)}\s+(?:to|with|in|at|on|for|about|by|of)\b", str(
                        p.get("pattern") if isinstance(p, dict) else p
                    ).lower())
                    for p in (s0.get("patterns") or []) + (s0.get("gramexa") or [])
                )
                if (
                    ent.get("freq_tags")
                    or (ent.get("core_level") or 0) >= 1
                    or "not before noun" in s0_gram
                    or has_bound_prep_pat
                ):
                    return True
        return False
    # Fallback when PedLex is disabled: check WordNet adjective synset excluding core dynamic passives
    if wf_low in ("chosen", "built", "protected", "written", "called", "given", "taken", "made", "referred"):
        return False
    wn = cls.get_wordnet()
    if wn:
        for s in wn.synsets(wf_low):
            if s.pos in ("a", "s"):
                if s.get_related("similar") or any(
                    se.get_related("antonym") for se in s.senses()
                ):
                    return True
    return False


@functools.lru_cache(maxsize=4096)
def _cached_is_primary_verb_head(cls: Any, w_low: str, pedlex_on: bool) -> bool:
    if pedlex_on:
        ent = cls.get_ldoce_entry(w_low) or cls.get_ldoce_entry(f"{w_low}_1") or {}
        return "verb" in str(ent.get("pos") or "").lower()
    wn = cls.get_wordnet()
    if wn:
        syns = wn.synsets(w_low)
        if syns:
            return syns[0].pos == "v"
    return cls._is_base_verb_lemma(w_low)


@functools.lru_cache(maxsize=4096)
def _cached_is_attested_pedlex_pos(cls: Any, w_low: str, p_low: str, pedlex_on: bool) -> bool:
    if not pedlex_on:
        return True
    pos_aliases = {
        "v": ("verb",),
        "verb": ("verb",),
        "n": ("noun",),
        "noun": ("noun",),
        "a": ("adj", "adjective"),
        "adj": ("adj", "adjective"),
        "adjective": ("adj", "adjective"),
        "r": ("adv", "adverb"),
        "adv": ("adv", "adverb"),
        "adverb": ("adv", "adverb"),
    }.get(p_low, (p_low,))
    has_any_entry = False
    for key in (w_low, f"{w_low}_1", f"{w_low}_2", f"{w_low}_3", f"{w_low}_4"):
        ent = cls.get_ldoce_entry(key)
        if not ent:
            if key == w_low:
                continue
            break
        has_any_entry = True
        ent_pos = str(ent.get("pos") or "").lower()
        if any(alias in ent_pos for alias in pos_aliases):
            return True
        all_poses = [str(p).lower() for p in (ent.get("all_poses") or [])]
        if any(any(alias in ap for alias in pos_aliases) for ap in all_poses):
            senses = ent.get("senses") or []
            if not senses or not any(s.get("pos") for s in senses):
                return True
            sec_senses = [
                s for s in senses
                if any(alias in str(s.get("pos") or "").lower() for alias in pos_aliases)
            ]
            standalone_cnt = 0
            for s in sec_senses:
                if p_low in ("v", "verb"):
                    if " " in str(s.get("lexical_unit") or "").strip():
                        continue
                    pats = [str(p).strip() for p in (s.get("patterns") or []) if str(p).strip()]
                    if pats and all(
                        "↔" in p
                        or re.match(
                            rf"^{re.escape(w_low)}\s+(?:in|out|up|down|off|on|over|away|back|around|about|through)\b",
                            p.lower(),
                        )
                        for p in pats
                    ):
                        continue
                elif p_low in ("n", "noun"):
                    g_low = str(s.get("grammar") or "").lower()
                    has_nom_gram = any(k in g_low for k in ("countable", "uncountable", "singular", "plural"))
                    exs = [str(ex).strip().lower() for ex in (s.get("examples") or []) if str(ex).strip()]
                    if not has_nom_gram and exs and all(
                        re.search(rf"\b(?:on|in|at|of|for|to|by)\s+the\s+{re.escape(w_low)}\b", ex)
                        for ex in exs
                    ):
                        continue
                standalone_cnt += 1
            min_needed = 2 if p_low in ("v", "verb") else 1
            if standalone_cnt >= min_needed:
                return True
    if p_low in ("v", "verb"):
        return False
    return not has_any_entry


@functools.lru_cache(maxsize=2048)
def _cached_is_currency_unit_wn(cls: Any, w_low: str) -> bool:
    wn = cls.get_wordnet()
    if not wn:
        return False
    syns = wn.synsets(w_low, pos="n")
    if not syns:
        return False
    for h in syns[0].closure("hypernym"):
        if set(h.lemmas()) & {"monetary unit", "fractional monetary unit"}:
            return True
    return False


_WN_MEASUREMENT_HYPS = frozenset({
    "unit of measurement", "monetary unit", "fractional monetary unit",
    "temperature unit", "linear unit", "area unit", "volume unit",
    "weight unit", "mass unit", "capacity unit", "metric unit",
})
_WN_CALENDAR_HYPS = frozenset({"day of the week", "calendar month"})
_WN_CHEM_MINERAL_HYPS = frozenset({
    "chemical element", "mineral", "alkaloid", "rock",
    "igneous rock", "sedimentary rock", "metamorphic rock",
})
_WN_SPECIES_PARENT_HYPS = frozenset({
    "mammal", "bird", "fish", "reptile", "amphibian", "insect", "arachnid",
    "crustacean", "mollusk", "worm", "coelenterate", "echinoderm",
    "flower", "angiosperm", "flowering plant", "tree", "shrub", "woody plant",
    "herbaceous plant", "bulbous plant", "succulent", "fern", "moss", "fungus",
    "conifer", "grass", "edible fruit", "berry", "vegetable", "cereal", "grain",
})


@functools.lru_cache(maxsize=4096)
def _cached_untestable_quiz_wn_category(cls: Any, w_low: str) -> Optional[str]:
    wn = cls.get_wordnet()
    if not wn:
        return None
    wn_words = wn.words(w_low)
    if wn_words and all((x.lemma() or "")[:1].isupper() for x in wn_words):
        return "proper_noun"
    syns = wn.synsets(w_low, pos="n")
    if not syns:
        return None
    low_syns = [
        s for s in syns
        if any(lm[:1].islower() for lm in (s.lemmas() or []))
    ]
    if not low_syns:
        return None
    s0 = low_syns[0]
    lf = s0.lexfile() if hasattr(s0, "lexfile") else ""
    hyps = {lm.lower() for h in s0.closure("hypernym") for lm in (h.lemmas() or [])}
    if hyps & _WN_CALENDAR_HYPS:
        return "calendar"
    if lf == "noun.quantity" and (hyps & _WN_MEASUREMENT_HYPS):
        return "measurement_unit"
    if lf == "noun.substance" and (hyps & _WN_CHEM_MINERAL_HYPS):
        return "chem_mineral"
    if lf in ("noun.animal", "noun.plant", "noun.food") and (hyps & _WN_SPECIES_PARENT_HYPS):
        return "species"
    if lf == "noun.plant" and len(low_syns) > 1:
        direct_hyps = {lm.lower() for h in s0.hypernyms() for lm in (h.lemmas() or [])}
        if "wood" in direct_hyps:
            s1_hyps = {lm.lower() for h in low_syns[1].closure("hypernym") for lm in (h.lemmas() or [])}
            if s1_hyps & {"tree", "woody plant"}:
                return "species"
    return None


__all__ = ["DistractorGuardsValencyMixin"]
