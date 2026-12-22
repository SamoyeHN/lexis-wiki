"""Multi-tier candidate harvesting for vocabulary distractors."""

from __future__ import annotations

import logging
import math
import re
import zlib
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from .linguistic_rules_loader import get_adverb_functional_classes

logger = logging.getLogger("librarian.linguistics.vocab_distractors")


class DistractorVocabHarvestMixin:

    _ABSTRACT_ONTOLOGY_HYPERNYMS = {
        "oewn-00024900-n",  # state
        "oewn-13943868-n",  # condition, status
        "oewn-05207437-n",  # state, province
        "oewn-00023100-n",  # quality
        "oewn-00024444-n",  # attribute
        "oewn-00002137-n",  # abstraction, abstract entity
        "oewn-00001740-n",  # entity
        "oewn-00002684-n",  # physical object
        "oewn-00003553-n",  # whole, unit
        "oewn-00007347-n",  # attribute
        "oewn-00030761-n",  # psychological feature
    }

    @classmethod
    def _harvest_vocab_candidates(
        cls,
        wsd_ctx: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Executes Phase 2: Multi-tier candidate harvesting and coordinate ranking."""
        clean_target = wsd_ctx["clean_target"]
        pos = wsd_ctx["pos"]
        wn_pos = wsd_ctx["wn_pos"]
        context_anchor = wsd_ctx["context_anchor"]
        anchor_type = wsd_ctx["anchor_type"]
        target_count = wsd_ctx["target_count"]
        exclude_words = wsd_ctx["exclude_words"]
        definition = wsd_ctx["definition"]
        quote = wsd_ctx["quote"]
        wn = wsd_ctx["wn"]
        nlp = wsd_ctx["nlp"]
        target_synsets = wsd_ctx["target_synsets"]
        global_synonyms = wsd_ctx["global_synonyms"]
        ped_ox_syns = wsd_ctx["ped_ox_syns"]
        def_tokens = wsd_ctx["def_tokens"]
        target_lfs_set = wsd_ctx["target_lfs_set"]
        target_strictly_countable = wsd_ctx["target_strictly_countable"]
        target_strictly_uncountable = wsd_ctx["target_strictly_uncountable"]
        is_concrete_physical_noun = wsd_ctx["is_concrete_physical_noun"]
        target_is_informal = wsd_ctx["target_is_informal"]
        pedlex_signpost = wsd_ctx["pedlex_signpost"]
        pedlex_units = wsd_ctx["pedlex_units"]
        sense_antonyms = list(wsd_ctx["sense_antonyms"])

        _pos_ok = lambda lem: cls._pos_ok(lem, wn_pos=wn_pos)
        _is_primarily_adj_or_verb = cls._is_primarily_adj_or_verb
        _is_primarily_noun_or_adj_for_verb = cls._is_primarily_noun_or_adj_for_verb
        _is_informal_or_slang_distractor = lambda w: cls._is_informal_or_slang_distractor(
            w, wn_pos=wn_pos, target_is_informal=target_is_informal, target_lfs_set=target_lfs_set
        )
        _coord_sort_key = None
        _is_aligned_noun_coord = lambda cand_lem, sis_syn=None, hyper_syn=None: True

        # PedLex 6th Edition Thesaurus, Grammar Box Comparison Peers & Activator Integration (Tier 0: Primary Pedagogical Lexical Source)
        tier0_phrase_slot_peers: List[str] = []
        tier0_compound_adj_peers: List[str] = []
        tier0_compound_noun_peers: List[str] = []
        tier0_adv_functional_peers: List[str] = []
        tier0_adv_derived_peers: List[str] = []
        tier0_ldoce_thesaurus: List[str] = []
        tier0_oxford_topics: List[str] = []
        tier0_orthographic_confusables: List[str] = []
        seen = {clean_target}
        seen.update(sense_antonyms)

        _adv_classes_map: Dict[str, Set[str]] = (
            {k: set(v) for k, v in get_adverb_functional_classes().items()}
            if wn_pos == "r" else {}
        )
        _t_adv_classes: Set[str] = {k for k, members in _adv_classes_map.items() if clean_target in members}
        _closed_non_manner_classes = {"frequency", "time_aspect", "epistemic_stance", "degree", "focusing"}

        def _is_adv_class_compatible(cand_w: str) -> bool:
            if wn_pos != "r":
                return True
            cw = (cand_w or "").strip().lower()
            if not cw:
                return False
            if clean_target.endswith("ly") and not cw.endswith("ly") and cw in {"apart", "around", "away", "ahead", "aside", "abroad", "almost", "enough", "quite", "rather", "pretty"}:
                return False
            c_cls = {k for k, members in _adv_classes_map.items() if cw in members}
            if _t_adv_classes:
                if c_cls and not (_t_adv_classes & c_cls):
                    return False
                return True
            if c_cls & _closed_non_manner_classes:
                return False
            return True

        if wn_pos == "r":
            _cefr_rank = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
            _t_cefr_r = _cefr_rank.get((cls.get_word_cefr(clean_target) or "B1").upper(), 3)
            if _t_adv_classes:
                _func_cands: List[str] = []
                for _cls_name in sorted(_t_adv_classes):
                    for _fc in sorted(_adv_classes_map.get(_cls_name, set())):
                        if (
                            _fc != clean_target
                            and _fc not in seen
                            and _fc not in global_synonyms
                            and _fc not in exclude_words
                            and cls.is_exact_pedlex_headword(_fc)
                            and _pos_ok(_fc)
                            and cls.is_cefr_compliant_distractor(_fc, clean_target)
                            and not cls.are_same_word_family(_fc, clean_target)
                            and not cls.is_morphological_negation_pair(clean_target, _fc)
                            and not _is_informal_or_slang_distractor(_fc)
                            and not cls.double_key_collision(
                                clean_target, _fc, anchor=context_anchor, anchor_type=anchor_type, pos=pos, quote=quote
                            )[0]
                        ):
                            _func_cands.append(_fc)
                _func_cands = list(dict.fromkeys(_func_cands))
                _func_cands.sort(key=lambda w: (
                    abs(_cefr_rank.get((cls.get_word_cefr(w) or "B1").upper(), 3) - _t_cefr_r),
                    zlib.crc32(f"{clean_target}:{w}".encode("utf-8")),
                ))
                for _fc in _func_cands:
                    if _fc not in seen:
                        seen.add(_fc)
                        tier0_adv_functional_peers.append(_fc)
            elif clean_target.endswith("ly") and len(clean_target) > 4:
                _base_adj: Optional[str] = None
                if wn:
                    for _rs in wn.synsets(clean_target, pos="r")[:2]:
                        for _ps in _rs.get_related("pertainym"):
                            for _pw in _ps.words():
                                _pl = _pw.lemma().lower()
                                if _pl.isalpha() and cls.is_exact_pedlex_headword(_pl):
                                    _base_adj = _pl
                                    break
                            if _base_adj:
                                break
                        if _base_adj:
                            break
                if not _base_adj:
                    _stems = [clean_target[:-2], clean_target[:-2] + "e"]
                    if clean_target.endswith("ily"):
                        _stems.insert(0, clean_target[:-3] + "y")
                    if clean_target.endswith("ally"):
                        _stems.append(clean_target[:-4])
                    for _st in _stems:
                        if _st.isalpha() and cls.is_exact_pedlex_headword(_st):
                            _base_adj = _st
                            break
                if _base_adj:
                    _adj_pool: List[str] = []
                    _, _b_ants = cls.get_pedlex_and_oxford_synonyms_antonyms(_base_adj, pos="adj")
                    _adj_pool.extend(list(_b_ants)[:8])
                    if hasattr(cls, "get_ldoce_thesaurus"):
                        for _th in cls.get_ldoce_thesaurus(_base_adj, pos="adj"):
                            _tw = (_th.get("word") or "").strip().lower()
                            if _tw:
                                _adj_pool.append(_tw)
                    if hasattr(cls, "get_oxford_topic_peers"):
                        _adj_pool.extend(cls.get_oxford_topic_peers(_base_adj, pos="adj", limit=20))
                    for _ap in _adj_pool:
                        _ap_l = str(_ap or "").strip().lower()
                        if not _ap_l.isalpha():
                            continue
                        if _ap_l.endswith("ic") and _ap_l != "public":
                            _adv_cand = _ap_l + "ally"
                        elif _ap_l.endswith("le") and len(_ap_l) > 3 and _ap_l[-3] not in "aeiou":
                            _adv_cand = _ap_l[:-1] + "y"
                        elif _ap_l.endswith("y") and len(_ap_l) > 3 and _ap_l[-2] not in "aeiou":
                            _adv_cand = _ap_l[:-1] + "ily"
                        else:
                            _adv_cand = _ap_l + "ly"
                        if (
                            _adv_cand != clean_target
                            and _adv_cand not in seen
                            and _adv_cand not in global_synonyms
                            and _adv_cand not in exclude_words
                            and cls.is_exact_pedlex_headword(_adv_cand)
                            and _pos_ok(_adv_cand)
                            and _is_adv_class_compatible(_adv_cand)
                            and cls.is_cefr_compliant_distractor(_adv_cand, clean_target)
                            and not cls.are_same_word_family(_adv_cand, clean_target)
                            and not cls.is_morphological_negation_pair(clean_target, _adv_cand)
                            and not _is_informal_or_slang_distractor(_adv_cand)
                            and not cls.double_key_collision(
                                clean_target, _adv_cand, anchor=context_anchor, anchor_type=anchor_type, pos=pos, quote=quote
                            )[0]
                        ):
                            seen.add(_adv_cand)
                            tier0_adv_derived_peers.append(_adv_cand)

        thes_items = list(cls.get_ldoce_thesaurus(clean_target, pos=pos))
        t_gram_prof = cls.get_word_gram_profile(clean_target, pos=pos)
        for peer_w in t_gram_prof.get("comparison_peers", set()):
            thes_items.append({
                "word": peer_w,
                "form": "word",
                "distinction": definition or "",
                "grammar": "",
                "register": "",
                "concept": "",
                "is_grambox_peer": True,
            })

        if thes_items:
            # Rank items by content-word definition and quote overlap + syntactic slot clash bonus
            _thes_stopwords = {
                "the", "and", "for", "that", "with", "from", "into", "about", "over", "under", "between", "through",
                "something", "someone", "somebody", "anything", "anyone", "anybody", "everything", "everyone",
                "person", "people", "thing", "things", "way", "time", "part", "place", "kind", "type", "sort", "form",
                "act", "action", "state", "quality", "fact", "process", "example", "used", "using", "use", "make",
                "making", "made", "have", "having", "had", "give", "giving", "take", "taking", "get", "getting",
                "want", "wanting", "feel", "feeling", "show", "showing", "cause", "causing", "become", "becoming",
                "able", "very", "more", "most", "much", "many", "some", "other", "another", "such", "same", "different",
                "good", "bad", "high", "low", "large", "small", "long", "short", "new", "old", "young", "particular",
                "especially", "usually", "often", "always", "never", "when", "where", "which", "what", "who", "whom",
                "whose", "while", "because", "although", "though", "whether", "without", "within", "during", "before",
                "after", "above", "below", "around", "among", "against", "towards", "toward", "upon", "onto", "they",
                "them", "their", "theirs", "themselves", "you", "your", "yours", "yourself", "our", "ours", "his",
                "her", "hers", "its", "this", "that", "these", "those", "there", "here", "will", "would", "could",
                "should", "might", "must", "can", "may", "not", "only", "also", "even", "still", "just", "well",
                "than", "then", "too", "out", "off", "down", "back", "away", "one", "ones", "two", "all", "both",
                "each", "every", "either", "neither", "none", "own", "being", "been", "were", "was", "are", "does", "did",
            }
            q_words = {w for w in re.findall(r"\b[a-zA-Z]{3,}\b", (quote or "").lower()) if w not in _thes_stopwords}
            d_words = {w for w in re.findall(r"\b[a-zA-Z]{3,}\b", (definition or "").lower()) if w not in _thes_stopwords}
            content_words = d_words | q_words

            # Map each concept cluster to the target word's own distinction in that cluster (if present)
            # so polysemous targets (e.g. 'compulsion' sense 1 'strong desire' vs sense 2 'forcing/obligation')
            # do not pull Activator/Thesaurus clusters belonging to a different sense.
            cluster_self_distinction: Dict[str, Set[str]] = {}
            target_ortho_set = set(cls.orthographic_variants(clean_target)) if hasattr(cls, "orthographic_variants") else {clean_target}
            for it in thes_items:
                it_w = str(it.get("word", "")).strip().lower()
                it_concept = str(it.get("concept", "")).strip().lower()
                it_cluster_key = it_concept or (f"sec_{it.get('section_index')}" if it.get("section_index") is not None else "")
                if it_w in target_ortho_set and it_cluster_key:
                    self_toks = {
                        w for w in re.findall(r"\b[a-zA-Z]{3,}\b", (str(it.get("distinction", "")) + " " + it_concept).lower())
                        if w not in _thes_stopwords and w not in target_ortho_set
                    }
                    cluster_self_distinction[it_cluster_key] = self_toks

            scored_thes_items = []
            for it in thes_items:
                it_concept = str(it.get("concept", "")).strip().lower()
                it_cluster_key = it_concept or (f"sec_{it.get('section_index')}" if it.get("section_index") is not None else "")
                it_dist = str(it.get("distinction", "")).strip().lower()
                it_reg = str(it.get("register") or "").lower()
                if not target_is_informal and any(
                    r in it_reg for r in ("informal", "slang", "taboo", "old-fashioned", "old use", "biblical")
                ):
                    continue
                raw_cand_head = str(it.get("word", "")).strip().lower().split("/")[0].split()[0] if it.get("word") else ""
                has_clash = False
                if raw_cand_head:
                    has_clash, _ = cls.evaluate_syntactic_slot_clash(
                        clean_target, raw_cand_head,
                        anchor=context_anchor, anchor_type=anchor_type, pos=pos, quote=quote
                    )

                # POS-frame guard on Language Activator clusters:
                # Reject verb concept clusters ('to put something somewhere') when target is a noun/adjective,
                # and reject noun concept clusters ('a layer of...') when target is a verb.
                # Allow zero-derived noun peers whose distinction begins with 'to ' when they have a verified slot clash
                # (e.g. 'quick glance' vs 'gaze'/'stare'/'glare').
                if wn_pos != "v" and (it_concept.startswith("to ") or (it_dist.startswith("to ") and not has_clash)):
                    continue
                if wn_pos == "v" and it_concept and not it_concept.startswith("to ") and it_dist.startswith(("a ", "an ", "the ")):
                    continue
                if d_words and it_cluster_key in cluster_self_distinction and not it.get("is_grambox_peer"):
                    if not (cluster_self_distinction[it_cluster_key] & (d_words | q_words | ped_ox_syns)):
                        continue
                t_text = (it.get("word", "") + " " + it_dist + " " + it_concept).lower()
                t_toks = {w for w in re.findall(r"\b[a-zA-Z]{3,}\b", t_text) if w not in _thes_stopwords}
                overlap_score = len(t_toks & d_words) * 3 + len(t_toks & q_words)
                if has_clash:
                    overlap_score += 15

                # If definition/quote provided, filter out Activator/Thesaurus clusters with zero content-word overlap against the target sense
                # UNLESS the candidate has a verified syntactic slot clash or is a comparison peer
                if content_words and overlap_score == 0 and not it.get("is_grambox_peer") and not has_clash:
                    continue

                # Boost true Thesaurus distinction records slightly over broad Activator clusters
                if not it.get("concept"):
                    overlap_score += 1
                if it.get("is_grambox_peer"):
                    overlap_score += 5
                scored_thes_items.append((overlap_score, it))
            scored_thes_items.sort(key=lambda x: x[0], reverse=True)

            for _, it in scored_thes_items:
                raw_w = it.get("word", "").strip().lower()
                # Skip instructional template phrases containing 'etc'
                if "etc" in raw_w:
                    continue
                # If target is a single word and the entry is a concrete multi-word phrase
                # (e.g. 'breach of protocol', 'defy convention', 'a matter of convention'),
                # skip it to prevent dismantling collocations into false synonyms or action heads.
                if " " not in clean_target and it.get("form") == "phrase":
                    if not any(ph in raw_w.split() for ph in ("sb", "sth", "someone", "something", "oneself")):
                        continue
                # If phrase contains spaces and slashes (e.g. 'the Department of Science/English/Trade'),
                # it is a template frame when the first alternative itself contains a space (unless verb phrase);
                # if the first alternative is a single word (e.g. 'compete/take part'), keep single-word alternatives.
                if "/" in raw_w and wn_pos != "v":
                    parts_check = [p.strip() for p in raw_w.split("/") if p.strip()]
                    if parts_check and " " in parts_check[0]:
                        continue
                chunks = [ch.strip() for ch in raw_w.split("/")] if "/" in raw_w else [raw_w]
                for chunk in chunks:
                    if not chunk:
                        continue
                    parts = chunk.split()
                    cand = None
                    if len(parts) == 1:
                        cand = parts[0]
                    elif len(parts) >= 2:
                        # Extract verb head from verb phrases ONLY if followed by standard placeholders (e.g. 'perform sth')
                        # or bound prepositions (e.g. 'derive from', 'stem from', 'result from')
                        # Do NOT extract verb head from phrasal verbs or idiomatic phrases (e.g. 'come forward', 'let me')
                        if wn_pos == "v":
                            _light_verbs = {"make", "get", "have", "take", "give", "do", "put", "set", "keep", "let", "go", "come", "be"}
                            if (
                                len(parts) == 2
                                and parts[1] in ("sb", "sth", "someone", "something", "oneself")
                                and parts[0].lower() not in _light_verbs
                            ):
                                cand = parts[0]
                            elif (
                                len(parts) == 2
                                and parts[1] in cls._STANDARD_PREPOSITIONS
                                and parts[0].lower() not in _light_verbs
                            ):
                                cand = parts[0]
                            else:
                                continue
                        # Extract noun head from noun phrases (e.g. 'branch of', 'facilities for', 'member of')
                        elif wn_pos == "n" and parts[1] in ("of", "for", "to", "in", "on", "with", "as", "sb", "sth"):
                            if len(parts) >= 3 and parts[-1] not in ("sb", "sth", "someone", "something", "oneself", "etc"):
                                continue
                            p_doc = nlp(parts[0])
                            if p_doc and p_doc[0].pos_ in ("NOUN", "PROPN"):
                                cand = parts[0]
                    if not cand or not cand.isalpha() or len(cand) < 3:
                        continue

                    if cls.is_exact_pedlex_headword(cand):
                        picked = cand
                    else:
                        cand_doc = nlp(cand)
                        cand_lemma = cand_doc[0].lemma_.lower()
                        picked = cand_lemma if cls.is_exact_pedlex_headword(cand_lemma) else cand
                    has_picked_clash, _ = cls.evaluate_syntactic_slot_clash(
                        clean_target, picked,
                        anchor=context_anchor, anchor_type=anchor_type, pos=pos, quote=quote
                    )
                    # Differentiated PedLex Thesaurus peers (e.g. 'loan' vs 'mortgage'/'overdraft' under anchor 'of')
                    # are curated contrastive peers: allow direct synset synonyms ONLY when a bound prepositional
                    # anchor or syntactic slot clash strictly rules them out, and never when the candidate literally
                    # defines the target word in its dictionary definition (e.g. 'interested' in 'intrigued').
                    is_anchor_discriminated_peer = bool(
                        context_anchor
                        and anchor_type == "prep"
                        and picked not in d_words
                        and cls.lemma_of(picked) not in d_words
                        and (
                            wn_pos != "n"
                            or (
                                it.get("section_index") is not None
                                and context_anchor.lower() not in ("into", "between")
                                and clean_target not in cls.get_strict_pedlex_and_oxford_synonyms(picked, pos="noun")
                                and cls.lemma_of(clean_target) not in cls.get_strict_pedlex_and_oxford_synonyms(picked, pos="noun")
                            )
                        )
                        and not cls.double_key_collision(
                            clean_target, picked,
                            anchor=context_anchor, anchor_type=anchor_type, pos=pos, quote=quote
                        )[0]
                    )

                    if (
                        picked
                        and picked != clean_target
                        and picked not in seen
                        and (picked not in global_synonyms or has_picked_clash or is_anchor_discriminated_peer)
                        and not cls.are_same_word_family(picked, clean_target)
                        and not any(cls.are_same_word_family(picked, existing) for existing in tier0_ldoce_thesaurus)
                        and not cls._is_collocational_partner(clean_target, picked)
                        and _pos_ok(picked)
                        and cls.is_cefr_compliant_distractor(picked, clean_target)
                        and not _is_informal_or_slang_distractor(picked)
                    ):
                        cand_entry = cls.get_ldoce_entry(picked)
                        if cand_entry:
                            c_primary = (cand_entry.get("pos") or "").lower()
                            c_poses = [p.lower() for p in cand_entry.get("all_poses", [c_primary])]
                            c_senses = cand_entry.get("senses") or []
                            if wn_pos == "n":
                                if not any("noun" in p and "pronoun" not in p for p in c_poses):
                                    continue
                                # Reject if primary PedLex POS is verb or adjective unless it has an attested noun sense
                                if c_primary in ("verb", "adjective", "adverb") and not any(s.get("pos") == "noun" for s in c_senses):
                                    continue
                                if not cls.is_noun_ontology_compatible(clean_target, picked, target_synsets=target_synsets):
                                    continue
                            elif wn_pos == "v":
                                if not any("verb" in p for p in c_poses):
                                    continue
                                if c_primary in ("noun", "adjective", "adverb") and not any(s.get("pos") == "verb" for s in c_senses):
                                    continue
                                if not cls.is_verb_ontology_compatible(clean_target, picked, target_synsets=target_synsets):
                                    continue
                            elif wn_pos == "a":
                                if not any("adj" in p for p in c_poses):
                                    continue
                                if not cls.distractor_occupies_slot(picked, "adj"):
                                    continue
                                # Reject words whose adjective senses are strictly [only before noun] when target is not attributive-only
                                adj_senses = [s for s in c_senses if s.get("pos") == "adjective"]
                                if adj_senses and all("[only before noun]" in str(s.get("grammar") or "") for s in adj_senses):
                                    t_entry = cls.get_ldoce_entry(clean_target)
                                    t_grams = [str(s.get("grammar") or "") for s in ((t_entry or {}).get("senses") or [])]
                                    if not (t_grams and all("[only before noun]" in g for g in t_grams)):
                                        continue
                        if not _is_adv_class_compatible(picked):
                            continue
                        seen.add(picked)
                        tier0_ldoce_thesaurus.append(picked)
                        # Cluster Throttling: pick at most 1 distinct distractor per Thesaurus/Activator entry
                        break
                if len(tier0_ldoce_thesaurus) >= target_count * 2:
                    break

        # Tier 2: oxford_thesaurus valency-clash harvesting when LDOCE LLA/Thesaurus is sparse
        if (
            len(tier0_ldoce_thesaurus) < target_count
            and anchor_type in ("prep", "to_inf", "gerund", "sb_to_do", "that_clause")
            and ped_ox_syns
        ):
            for ox_cand in sorted(ped_ox_syns):
                cand = (ox_cand or "").strip().lower()
                if (
                    not cand
                    or not cand.isalpha()
                    or cand == clean_target
                    or cand in seen
                    or not cls.is_exact_pedlex_headword(cand)
                    or not _pos_ok(cand)
                    or not cls.is_cefr_compliant_distractor(cand, clean_target)
                    or _is_informal_or_slang_distractor(cand)
                    or cls.are_same_word_family(cand, clean_target)
                ):
                    continue
                admitted, _ = cls.evaluate_distractor_by_construct(
                    clean_target,
                    cand,
                    slot_context={
                        "anchor": context_anchor,
                        "anchor_type": anchor_type,
                        "pos": pos,
                        "quote": quote,
                    },
                    construct_mode="valency_collocation",
                )
                if admitted:
                    seen.add(cand)
                    tier0_ldoce_thesaurus.append(cand)
                    if len(tier0_ldoce_thesaurus) >= target_count * 2:
                        break

        # Tier 2.7 (Declarative Partitive-of Family Track):
        # For `a + [partitive/burst noun] + of + [noun]` (e.g. `a spasm of fear`), harvest
        # syntactically parallel cross-family partitives that are semantically orthogonal (0 double-key).
        if wn_pos == "n" and (
            str(context_anchor or "").strip().lower() == "of"
            or re.search(rf"\b{re.escape(clean_target)}\s+of\b", (quote or "").lower())
        ):
            from .linguistic_rules_loader import get_partitive_of_families

            tier0_partitive_peers: List[str] = []
            for _fam_spec in get_partitive_of_families().values():
                _members = {m.lower() for m in (_fam_spec.get("members") or [])}
                if clean_target in _members:
                    for _p_cand in (_fam_spec.get("safe_cross_distractors") or []):
                        p_clean = (_p_cand or "").strip().lower()
                        if (
                            not p_clean
                            or not p_clean.isalpha()
                            or p_clean == clean_target
                            or p_clean in seen
                            or p_clean in global_synonyms
                            or not cls.is_exact_pedlex_headword(p_clean)
                            or not _pos_ok(p_clean)
                            or not cls.is_cefr_compliant_distractor(p_clean, clean_target)
                            or cls.are_same_word_family(p_clean, clean_target)
                        ):
                            continue
                        if cls.double_key_collision(
                            clean_target,
                            p_clean,
                            anchor=context_anchor,
                            anchor_type=anchor_type,
                            pos=pos,
                            quote=quote,
                        )[0]:
                            continue
                        seen.add(p_clean)
                        tier0_partitive_peers.append(p_clean)
                        if len(tier0_partitive_peers) >= target_count * 2:
                            break
                    break
            if len(tier0_partitive_peers) >= target_count:
                return {
                    "partitive_short_circuit": True,
                    "tier0_phrase_slot_peers": tier0_partitive_peers,
                    "tier0_compound_adj_peers": [],
                    "tier0_compound_noun_peers": [],
                    "tier0_adv_functional_peers": [],
                    "tier0_adv_derived_peers": [],
                    "tier0_ldoce_thesaurus": [],
                    "tier0_oxford_topics": [],
                    "tier0_orthographic_confusables": [],
                    "tier1_synonyms": [],
                    "tier2_hyponyms": [],
                    "tier2_satellites": [],
                    "tier3_attributes": [],
                    "tier3_coordinates": [],
                    "candidates": [],
                    "sense_antonyms": [],
                    "_is_collective_noun_target": False,
                    "_is_aligned_noun_coord": lambda _cand: False,
                }
            tier0_phrase_slot_peers.extend(tier0_partitive_peers)

        # Tier 2.7b (Curated Classic Derivational False-Friends Track):
        # Harvest distinct-meaning same-root derivational confusables (e.g. sensible -> sensitive/sensational,
        # considerable -> considerate, conscience -> consciousness/consensus) ahead of generic fillers.
        if wn_pos in ("a", "n"):
            from .linguistic_rules_loader import get_confusable_derivational_clusters

            _deriv_key = "adj" if wn_pos == "a" else "noun"
            _deriv_accepted: List[str] = []
            for _cl in get_confusable_derivational_clusters().get(_deriv_key, []):
                _cl_low = [str(x).strip().lower() for x in _cl if str(x).strip()]
                if clean_target in _cl_low:
                    for _p_cand in _cl_low:
                        if (
                            not _p_cand
                            or _p_cand == clean_target
                            or _p_cand in seen
                            or _p_cand in global_synonyms
                            or not cls.is_exact_pedlex_headword(_p_cand)
                            or not _pos_ok(_p_cand)
                            or not cls.is_cefr_compliant_distractor(_p_cand, clean_target)
                        ):
                            continue
                        if cls.double_key_collision(
                            clean_target,
                            _p_cand,
                            anchor=context_anchor,
                            anchor_type=anchor_type,
                            pos=pos,
                            quote=quote,
                        )[0]:
                            continue
                        seen.add(_p_cand)
                        _deriv_accepted.append(_p_cand)
                    break
            if len(_deriv_accepted) >= target_count:
                return {
                    "partitive_short_circuit": True,
                    "short_circuit_tag": "derivational_confusable",
                    "tier0_phrase_slot_peers": _deriv_accepted,
                    "tier0_compound_adj_peers": [],
                    "tier0_compound_noun_peers": [],
                    "tier0_adv_functional_peers": [],
                    "tier0_adv_derived_peers": [],
                    "tier0_ldoce_thesaurus": [],
                    "tier0_oxford_topics": [],
                    "tier0_orthographic_confusables": [],
                    "tier1_synonyms": [],
                    "tier2_hyponyms": [],
                    "tier2_satellites": [],
                    "tier3_attributes": [],
                    "tier3_coordinates": [],
                    "candidates": [],
                    "sense_antonyms": [],
                    "_is_collective_noun_target": False,
                    "_is_aligned_noun_coord": lambda _cand: False,
                }
            if _deriv_accepted:
                if wn_pos == "a":
                    tier0_compound_adj_peers = _deriv_accepted + tier0_compound_adj_peers
                else:
                    tier0_compound_noun_peers = _deriv_accepted + tier0_compound_noun_peers

        # Tier 2.8 (Unified Bound-Phrase Slot-Template Track via ldoce_phrase_index):
        # For single-word targets inside bound phrase slots (`in ____`, `in ____ of`, `give ____ to`, `at a ____`),
        # harvest attested slot-filling peers ahead of free-word Oxford Topics & orthographic confusables.
        t_cefr = cls._lexicon_profile(clean_target)[2] or "B1"
        target_ceiling = cls.cefr_ceiling(t_cefr, "support")
        _eff_passage = (cls.get_current_passage_cefr() or "").strip().upper()
        _slot_ceiling = cls.cefr_ceiling(_eff_passage, "support") if _eff_passage else target_ceiling
        if cls.CEFR_ORDER.get(target_ceiling, 6) < cls.CEFR_ORDER.get(_slot_ceiling, 6):
            _slot_ceiling = target_ceiling
        _canon_pos_slot = {"n": "noun", "v": "verb", "a": "adj", "r": "adv"}.get(wn_pos, str(pos or "").lower())
        _slot_tpl = cls.extract_bound_phrase_slot_template(
            quote,
            clean_target,
            _canon_pos_slot,
            anchor=context_anchor,
            anchor_type=anchor_type,
        )
        if _slot_tpl and len(tier0_phrase_slot_peers) < target_count * 2:
            slot_peers = cls.query_phrase_slot_peers(
                _slot_tpl,
                clean_target,
                pos or wn_pos,
                max_cefr=_slot_ceiling,
                exclude_words=seen | global_synonyms,
                limit=40,
            )
            for sp_cand in slot_peers:
                if (
                    not sp_cand
                    or not sp_cand.isalpha()
                    or sp_cand == clean_target
                    or sp_cand in seen
                    or sp_cand in global_synonyms
                    or not cls.is_exact_pedlex_headword(sp_cand)
                    or not _pos_ok(sp_cand)
                    or not cls.is_cefr_compliant_distractor(sp_cand, clean_target)
                    or _is_informal_or_slang_distractor(sp_cand)
                    or cls.are_same_word_family(sp_cand, clean_target)
                ):
                    continue
                if cls.double_key_collision(
                    clean_target,
                    sp_cand,
                    anchor=context_anchor,
                    anchor_type=anchor_type,
                    pos=pos,
                    quote=quote,
                )[0]:
                    continue
                seen.add(sp_cand)
                tier0_phrase_slot_peers.append(sp_cand)
                if len(tier0_phrase_slot_peers) >= target_count * 2:
                    break

        # Tier 3 (Universal Thematic Co-hyponym Track): OALD 10 Oxford Topics + Discriminative Cue Gate
        # Unlocked across all CEFR levels (A1 through C2). Gated by target ceiling rank and physical CEFR floor.
        _is_target_causative_psych_verb = bool(
            wn_pos == "v"
            and cls.is_causative_psych_verb(
                clean_target,
                definition=definition,
                target_synsets=target_synsets,
            )
        )
        if len(tier0_phrase_slot_peers) + len(tier0_ldoce_thesaurus) + len(tier0_oxford_topics) < target_count * 2:
            has_discriminative_cue = bool(context_anchor) or bool(quote and len(quote.split()) >= 5)
            if has_discriminative_cue:
                topic_peers = cls.get_oxford_topic_peers(
                    clean_target,
                    pos or wn_pos,
                    max_cefr=target_ceiling,
                    limit=16,
                    quote=quote,
                    definition=definition,
                    target_synsets=target_synsets,
                    anchor=context_anchor,
                    signpost=wsd_ctx.get("pedlex_signpost"),
                    sense_topics=wsd_ctx.get("sense_topics"),
                )
                _sense_ant_set = {
                    str(a).strip().lower() for a in (wsd_ctx.get("sense_antonyms") or ()) if a
                }
                for raw_peer in topic_peers:
                    peer = (raw_peer or "").strip().lower()
                    if (
                        not peer
                        or not peer.isalpha()
                        or peer == clean_target
                        or peer in seen
                        or peer in global_synonyms
                        or peer in _sense_ant_set
                        or not cls.is_exact_pedlex_headword(peer)
                        or not _pos_ok(peer)
                        or not cls.is_cefr_compliant_distractor(peer, clean_target)
                        or _is_informal_or_slang_distractor(peer)
                        or cls.are_same_word_family(peer, clean_target)
                    ):
                        continue
                    if wn_pos == "n":
                        if cls._is_collocational_partner(clean_target, peer):
                            continue
                        if not cls.is_noun_ontology_compatible(
                            clean_target, peer, target_synsets=target_synsets
                        ):
                            continue
                        if (
                            wsd_ctx.get("has_auditory_context")
                            or (context_anchor and context_anchor.lower() in getattr(cls, "_AUDITORY_PREDICATES", set()))
                        ) and wn and any(
                            getattr(ts, "lexfile", lambda: "")() in ("noun.communication", "noun.sound")
                            for ts in (target_synsets or [])
                        ):
                            _p_syns_aud = wn.synsets(peer, "n")
                            if _p_syns_aud and not any(
                                ps.lexfile() in ("noun.communication", "noun.sound", "noun.event")
                                for ps in _p_syns_aud
                            ):
                                continue
                    if wn_pos == "v" and not cls.is_verb_ontology_compatible(
                        clean_target, peer, target_synsets=target_synsets
                    ):
                        continue
                    if wn and target_synsets:
                        _t_lfs_topic = {getattr(ts, "lexfile", lambda: "")() for ts in target_synsets if getattr(ts, "lexfile", lambda: "")()}
                        if wn_pos == "v" and _t_lfs_topic == {"verb.motion"}:
                            _p_v_syns = wn.synsets(peer, "v")
                            if _p_v_syns and not any(ps.lexfile() in ("verb.motion", "verb.contact") for ps in _p_v_syns):
                                continue
                        elif wn_pos == "n" and (_t_lfs_topic == {"noun.feeling"} or (_t_lfs_topic == {"noun.Tops"} and "feeling" in (definition or "").lower())):
                            _p_n_syns = wn.synsets(peer, "n")
                            if _p_n_syns and not any(
                                ps.lexfile() in ("noun.feeling", "noun.cognition", "noun.attribute", "noun.phenomenon")
                                for ps in _p_n_syns
                            ):
                                continue
                    if _is_target_causative_psych_verb and not cls.is_causative_psych_verb(peer):
                        continue
                    if wn_pos == "v" and anchor_type != "prep":
                        _t_ent_v = cls.get_ldoce_entry(clean_target) or {}
                        _t_v_g = ""
                        for _ts in (_t_ent_v.get("senses") or []):
                            if "verb" in str(_ts.get("pos") or _t_ent_v.get("pos") or "").lower():
                                _t_v_g = str(_ts.get("grammar") or "").lower()
                                break
                        _p_ent_v = cls.get_ldoce_entry(peer) or {}
                        _p_v_g = ""
                        for _ps in (_p_ent_v.get("senses") or []):
                            if "verb" in str(_ps.get("pos") or _p_ent_v.get("pos") or "").lower():
                                _p_v_g = str(_ps.get("grammar") or "").lower()
                                break
                        _t_trans = "transitive" in _t_v_g and "intransitive" not in _t_v_g
                        _p_intrans = "intransitive" in _p_v_g and "transitive" not in _p_v_g.replace("intransitive", "")
                        if (anchor_type == "object" or _t_trans) and _p_intrans:
                            continue
                    elif wn_pos == "v" and anchor_type == "prep" and context_anchor:
                        _prep_anc = context_anchor.strip().lower()
                        if cls._verb_has_intransitive_prep_pattern(clean_target, _prep_anc):
                            _p_ent_v = cls.get_ldoce_entry(peer) or {}
                            _p_v_grams = [
                                str(_ps.get("grammar") or "").lower()
                                for _ps in (_p_ent_v.get("senses") or [])
                                if "verb" in str(_ps.get("pos") or _p_ent_v.get("pos") or "").lower()
                            ]
                            _p_pure_trans = bool(_p_v_grams) and all(
                                "transitive" in g and "intransitive" not in g for g in _p_v_grams
                            )
                            if (
                                _p_pure_trans
                                and _prep_anc not in cls.get_governed_prepositions(peer, pos="verb")
                                and not cls._verb_has_intransitive_prep_pattern(peer, _prep_anc)
                            ):
                                continue
                    if not _is_adv_class_compatible(peer):
                        continue
                    if cls.double_key_collision(
                        clean_target,
                        peer,
                        anchor=context_anchor,
                        anchor_type=anchor_type,
                        pos=pos,
                        quote=quote,
                    )[0]:
                        continue
                    seen.add(peer)
                    tier0_oxford_topics.append(peer)
                    if len(tier0_phrase_slot_peers) + len(tier0_ldoce_thesaurus) + len(tier0_oxford_topics) >= target_count * 2:
                        break

        # Tier 3b (Object-Experiencer Causative Psych Verb Track):
        # For causative emotion verbs (`[Stimulus] V [Experiencer]`, e.g. `annoy`, `surprise`, `frighten`),
        # dynamically harvest same-argument-structure causative psych verbs from LDOCE when `feelings`
        # topic peers are exhausted after filtering out Experiencer-Subject verbs (`fancy`, `fear`, `love`).
        if (
            _is_target_causative_psych_verb
            and len(tier0_phrase_slot_peers) + len(tier0_ldoce_thesaurus) + len(tier0_oxford_topics) < target_count * 2
        ):
            psych_peers = cls.get_causative_psych_verb_peers(
                clean_target,
                max_cefr=_slot_ceiling,
                exclude_words=seen | global_synonyms,
                limit=30,
            )
            for p_cand in psych_peers:
                if (
                    not p_cand
                    or not p_cand.isalpha()
                    or p_cand == clean_target
                    or p_cand in seen
                    or p_cand in global_synonyms
                    or not cls.is_exact_pedlex_headword(p_cand)
                    or not _pos_ok(p_cand)
                    or not cls.is_cefr_compliant_distractor(p_cand, clean_target)
                    or _is_informal_or_slang_distractor(p_cand)
                    or cls.are_same_word_family(p_cand, clean_target)
                    or not cls.is_verb_ontology_compatible(clean_target, p_cand, target_synsets=target_synsets)
                ):
                    continue
                if cls.double_key_collision(
                    clean_target,
                    p_cand,
                    anchor=context_anchor,
                    anchor_type=anchor_type,
                    pos=pos,
                    quote=quote,
                )[0]:
                    continue
                seen.add(p_cand)
                tier0_oxford_topics.append(p_cand)
                if len(tier0_phrase_slot_peers) + len(tier0_ldoce_thesaurus) + len(tier0_oxford_topics) >= target_count * 2:
                    break

        # Tier 3c (Morphological Symmetry Track for Hyphenated Compound Adjectives):
        # Prevents hyphenated compound adjectives (`well-kept`, `old-fashioned`, `hard-working`)
        # from degrading to single-word giveaways (`broken`, `gone`, `fallen`).
        if wn_pos == "a" and "-" in clean_target:
            _comp_def_stop = {
                "kept", "good", "very", "used", "person", "someone", "something", "somebody",
                "people", "thing", "things", "made", "done", "well", "about", "with", "from",
                "that", "this", "have", "having", "been", "more", "most", "often", "usually",
                "especially", "rather", "quite", "kind", "type", "time", "long", "similar",
                "ideas", "relating", "known",
            }
            _t_ent_comp = cls.get_ldoce_entry(clean_target) or {}
            _t_defs_all = " ".join(
                [str(definition or "")]
                + [str(s.get("definition") or "") for s in (_t_ent_comp.get("senses") or [])]
            ).lower()
            _t_def_toks = {
                t for t in re.findall(r"[a-z]{4,}", _t_defs_all)
                if t not in _comp_def_stop
            }
            _t_comp_prefix = clean_target.split("-", 1)[0]
            comp_peers = cls.get_hyphenated_compound_adj_peers(
                clean_target,
                max_cefr=_slot_ceiling,
                exclude_words=seen | global_synonyms,
                limit=30,
            )
            for c_cand in comp_peers:
                if (
                    not c_cand
                    or not re.fullmatch(r"[a-z]+-[a-z]+", c_cand)
                    or c_cand == clean_target
                    or c_cand in seen
                    or c_cand in global_synonyms
                    or not cls.is_exact_pedlex_headword(c_cand)
                    or not cls.is_cefr_compliant_distractor(c_cand, clean_target)
                    or _is_informal_or_slang_distractor(c_cand)
                ):
                    continue
                c_ent = cls.get_ldoce_entry(c_cand) or {}
                c_defs_all = " ".join(
                    str(s.get("definition") or "") for s in (c_ent.get("senses") or [])
                ).lower()
                if clean_target in c_defs_all or c_cand in _t_defs_all:
                    continue
                if _t_def_toks:
                    c_def_toks = {
                        t for t in re.findall(r"[a-z]{4,}", c_defs_all)
                        if t not in _comp_def_stop
                    }
                    overlap_cnt = len(_t_def_toks & c_def_toks)
                    same_comp_prefix = c_cand.split("-", 1)[0] == _t_comp_prefix
                    if (same_comp_prefix and overlap_cnt >= 1) or overlap_cnt >= 2:
                        continue
                if cls.double_key_collision(
                    clean_target,
                    c_cand,
                    anchor=context_anchor,
                    anchor_type=anchor_type,
                    pos=pos,
                    quote=quote,
                )[0]:
                    continue
                seen.add(c_cand)
                tier0_compound_adj_peers.append(c_cand)
                if len(tier0_compound_adj_peers) >= target_count * 2:
                    break

        # Tier 3d (Morphological Symmetry Track for Standalone Hyphenated Compound Nouns):
        # Prevents standalone hyphenated nouns (`check-in`, `break-in`, `follow-up`)
        # from degrading to unrelated single-word concrete nouns when no bound phrase slot matched.
        if wn_pos == "n" and "-" in clean_target and len(tier0_phrase_slot_peers) < target_count:
            comp_n_peers = cls.get_hyphenated_compound_noun_peers(
                clean_target,
                max_cefr=_slot_ceiling,
                exclude_words=seen | global_synonyms,
                limit=30,
            )
            for cn_cand in comp_n_peers:
                if (
                    not cn_cand
                    or not re.fullmatch(r"[a-z]+-[a-z]+", cn_cand)
                    or cn_cand == clean_target
                    or cn_cand in seen
                    or cn_cand in global_synonyms
                    or not cls.is_exact_pedlex_headword(cn_cand)
                    or not cls.is_cefr_compliant_distractor(cn_cand, clean_target)
                    or _is_informal_or_slang_distractor(cn_cand)
                ):
                    continue
                if _slot_ceiling in ("A1", "A2", "B1"):
                    cn_ent = cls.get_ldoce_entry(cn_cand) or {}
                    cn_oald = cls.get_oald_pos_cefr_info(cn_cand, "noun")
                    has_common_freq = (
                        int(cn_ent.get("core_level") or 0) >= 1
                        or bool(cn_ent.get("freq_tags"))
                        or bool(cn_oald and cn_oald[2])
                    )
                    has_niche_reg = any(
                        t in str(s.get("register") or "").lower()
                        for s in (cn_ent.get("senses") or [])[:2]
                        for t in ("technical", "law", "legal", "medical", "formal", "old-fashioned")
                    )
                    if not has_common_freq or has_niche_reg:
                        continue
                if cls.double_key_collision(
                    clean_target,
                    cn_cand,
                    anchor=context_anchor,
                    anchor_type=anchor_type,
                    pos=pos,
                    quote=quote,
                )[0]:
                    continue
                seen.add(cn_cand)
                tier0_compound_noun_peers.append(cn_cand)
                if len(tier0_compound_noun_peers) >= target_count * 2:
                    break

        # Tier 3a (Open-Slot Orthographic/Morphological Confusables Track):
        # For non-prepositional open slots where semantic peers risk double-keys, harvest
        # same-POS, ontology-compatible orthographic/suffix confusables (e.g. freedom -> wisdom, kingdom;
        # preserve -> reserve, deserve, observe; attention -> intention, invention).
        _clean_prep_anc = (context_anchor or "").strip().lower()
        if len(tier0_phrase_slot_peers) + len(tier0_ldoce_thesaurus) + len(tier0_oxford_topics) < target_count * 2 and not (
            anchor_type == "prep" and _clean_prep_anc not in ("", "of", "in")
        ):
            conf_peers = cls.get_orthographic_confusables(
                clean_target,
                pos=pos or wn_pos,
                limit=max(target_count * 2, 6),
                exclude_words=seen | global_synonyms | set(exclude_words),
                target_synsets=target_synsets,
                context_anchor=context_anchor,
                anchor_type=anchor_type,
                quote=quote,
            )
            added_conf = 0
            for raw_peer in conf_peers:
                peer = (raw_peer or "").strip().lower()
                if (
                    not peer
                    or not peer.isalpha()
                    or peer == clean_target
                    or peer in seen
                    or peer in global_synonyms
                    or not cls.is_exact_pedlex_headword(peer)
                    or not _pos_ok(peer)
                    or not cls.is_cefr_compliant_distractor(peer, clean_target)
                    or _is_informal_or_slang_distractor(peer)
                    or cls.are_same_word_family(peer, clean_target)
                ):
                    continue
                if wn_pos == "n" and _is_primarily_adj_or_verb(peer):
                    continue
                if wn_pos == "n" and not cls.is_noun_ontology_compatible(clean_target, peer, target_synsets=target_synsets):
                    continue
                if not _is_adv_class_compatible(peer):
                    continue
                if cls.double_key_collision(
                    clean_target,
                    peer,
                    anchor=context_anchor,
                    anchor_type=anchor_type,
                    pos=pos,
                    quote=quote,
                )[0]:
                    continue
                seen.add(peer)
                tier0_orthographic_confusables.append(peer)
                added_conf += 1
                if added_conf >= target_count or len(tier0_ldoce_thesaurus) + len(tier0_oxford_topics) + len(tier0_orthographic_confusables) >= target_count * 2:
                    break

        # Tier 3a-bis (Dynamic Same-Root Different-Prefix Track):
        # Harvest up to 1-2 morphological prefix-swap peers (e.g. persist -> insist/resist,
        # displace -> misplace/replace, outlook -> outbreak/outset) for open-slot items.
        if (
            wn_pos in ("v", "n", "a")
            and not tier0_phrase_slot_peers
            and not tier0_compound_adj_peers
            and not tier0_compound_noun_peers
        ):
            swap_cap = 1 if tier0_ldoce_thesaurus else min(2, target_count)
            swap_peers = cls.get_prefix_swap_peers(
                clean_target,
                pos=pos or wn_pos,
                limit=6,
                exclude_words=seen | global_synonyms | set(exclude_words),
                context_anchor=context_anchor,
                anchor_type=anchor_type,
                quote=quote,
            )
            prefix_swap_accepted: List[str] = []
            for raw_peer in swap_peers:
                peer = (raw_peer or "").strip().lower()
                if (
                    not peer
                    or not peer.isalpha()
                    or peer == clean_target
                    or peer in seen
                    or peer in global_synonyms
                    or not cls.is_exact_pedlex_headword(peer)
                    or not _pos_ok(peer)
                    or not cls.is_cefr_compliant_distractor(peer, clean_target)
                    or _is_informal_or_slang_distractor(peer)
                    or cls.are_same_word_family(peer, clean_target)
                ):
                    continue
                if wn_pos == "n" and (
                    _is_primarily_adj_or_verb(peer)
                    or not cls.is_noun_ontology_compatible(clean_target, peer, target_synsets=target_synsets)
                ):
                    continue
                seen.add(peer)
                prefix_swap_accepted.append(peer)
                if len(prefix_swap_accepted) >= swap_cap:
                    break
            if prefix_swap_accepted:
                tier0_ldoce_thesaurus = prefix_swap_accepted + tier0_ldoce_thesaurus

        # Tier 3b (Distributional Semantic-Field Track): LDOCE Collocation Bipartite Graph Peers
        # Covers cross-topic / abstract words absent from OALD 10 Oxford Topics (e.g. freedom, ability, awareness)
        if len(tier0_ldoce_thesaurus) + len(tier0_oxford_topics) + len(tier0_orthographic_confusables) < target_count * 2:
            coll_peers = cls.get_collocation_graph_peers(
                clean_target, pos or wn_pos, limit=30
            )
            for raw_peer in coll_peers:
                peer = (raw_peer or "").strip().lower()
                if (
                    not peer
                    or not peer.isalpha()
                    or peer == clean_target
                    or peer in seen
                    or peer in global_synonyms
                    or not cls.is_exact_pedlex_headword(peer)
                    or not _pos_ok(peer)
                    or not cls.is_cefr_compliant_distractor(peer, clean_target)
                    or _is_informal_or_slang_distractor(peer)
                    or cls.are_same_word_family(peer, clean_target)
                ):
                    continue
                if wn_pos == "n" and _is_primarily_adj_or_verb(peer):
                    continue
                if cls.double_key_collision(
                    clean_target,
                    peer,
                    anchor=context_anchor,
                    anchor_type=anchor_type,
                    pos=pos,
                    quote=quote,
                )[0]:
                    continue
                seen.add(peer)
                tier0_ldoce_thesaurus.append(peer)
                if len(tier0_ldoce_thesaurus) + len(tier0_oxford_topics) + len(tier0_orthographic_confusables) >= target_count * 2:
                    break

        tier0_semantic_slots = (
            len(tier0_phrase_slot_peers)
            + len(tier0_compound_adj_peers)
            + len(tier0_compound_noun_peers)
            + len(tier0_adv_functional_peers)
            + len(tier0_adv_derived_peers)
            + len(tier0_ldoce_thesaurus)
            + len(tier0_oxford_topics)
            + min(len(sense_antonyms), 1)
        )
        if not wsd_ctx.get("_wordnet_wsd_loaded", True):
            if cls._is_pedlex_disabled() or tier0_semantic_slots < target_count:
                cls._populate_wordnet_wsd_fallback(wsd_ctx)
                target_synsets = wsd_ctx["target_synsets"]
                target_lfs_set = wsd_ctx["target_lfs_set"]
                def_tokens = wsd_ctx["def_tokens"]
                target_strictly_countable = wsd_ctx["target_strictly_countable"]
                target_strictly_uncountable = wsd_ctx["target_strictly_uncountable"]
                is_concrete_physical_noun = wsd_ctx["is_concrete_physical_noun"]
                nlp = wsd_ctx["nlp"]
                for _ant in wsd_ctx["sense_antonyms"]:
                    if _ant not in sense_antonyms:
                        sense_antonyms.append(_ant)
                        seen.add(_ant)

        tier1_synonyms: List[str] = []
        tier2_satellites: List[str] = []
        tier3_attributes: List[str] = []
        tier2_hyponyms: List[str] = []
        tier3_coordinates: List[str] = []
        coord_hyper_overlap: Dict[str, int] = {}
        coord_domain_cues: Set[str] = set()

        for s in target_synsets:
            # Tier 1: Synonyms in synset (Only for nouns/adjectives; strictly banned for verbs)
            if wn_pos != "v":
                for sw in s.words():
                    lemma = sw.lemma().lower()
                    if (
                        lemma not in seen
                        and " " not in lemma
                        and "_" not in lemma
                        and "-" not in lemma
                        and cls.is_exact_pedlex_headword(lemma)
                        and cls.is_cefr_compliant_distractor(lemma, clean_target)
                        and not _is_informal_or_slang_distractor(lemma)
                    ):
                        if wn_pos == "n" and (_is_primarily_adj_or_verb(lemma) or not cls.is_exact_pedlex_headword(lemma)):
                            continue
                        if lemma in global_synonyms:
                            continue
                        seen.add(lemma)
                        tier1_synonyms.append(lemma)

            if wn_pos == "a":
                _t_entry_adj = cls.get_ldoce_entry(clean_target)
                _t_grams_adj = [str(ts.get("grammar") or "") for ts in ((_t_entry_adj or {}).get("senses") or [])]
                _t_is_attr_only = bool(_t_grams_adj and all("[only before noun]" in g for g in _t_grams_adj))

                def _is_valid_adj_candidate(cand_lemma: str, sim_synset=None) -> bool:
                    if sim_synset is not None and wn:
                        all_adj_syns = [x for x in wn.synsets(cand_lemma) if x.pos in ("a", "s")]
                        if all_adj_syns and sim_synset not in all_adj_syns[:3]:
                            return False
                    cand_entry = cls.get_ldoce_entry(cand_lemma)
                    if cand_entry:
                        c_primary = (cand_entry.get("pos") or "").lower()
                        c_poses = [p.lower() for p in cand_entry.get("all_poses", [c_primary])]
                        c_senses = cand_entry.get("senses") or []
                        if "predeterminer" in c_poses or c_primary == "adverb":
                            return False
                        if anchor_type == "modified_noun" and (
                            cand_lemma in cls._PREDICATIVE_ONLY_ADJS
                            or cls.get_word_gram_profile(cand_lemma, pos="adj").get("not_before_noun")
                        ):
                            return False
                        adj_senses = [cs for cs in c_senses if cs.get("pos") == "adjective"]
                        if adj_senses and all("[only before noun]" in str(cs.get("grammar") or "") for cs in adj_senses):
                            if not _t_is_attr_only:
                                return False
                    return True

                # For Adjectives: WordNet organizes concepts into Bipolar Clusters (Satellite Synset Harvester)
                # Tier 2: Satellite synsets (fine-grained descriptive neighbors in the bipolar cluster)
                sat_synsets = []
                if s.pos == "a":
                    sat_synsets.extend(s.get_related("also") + s.get_related("similar"))
                elif s.pos == "s":
                    for head in s.get_related("similar"):
                        sat_synsets.extend(head.get_related("also") + head.get_related("similar"))

                for sim in sat_synsets:
                    for sw in sim.words():
                        lemma = sw.lemma().lower()
                        if (
                            lemma not in seen
                            and (
                                lemma not in global_synonyms
                                or cls.evaluate_syntactic_slot_clash(
                                    clean_target, lemma, anchor=context_anchor, anchor_type=anchor_type, pos=pos, quote=quote
                                )[0]
                            )
                            and " " not in lemma
                            and "_" not in lemma
                            and "-" not in lemma
                            and cls.is_exact_pedlex_headword(lemma)
                            and _pos_ok(lemma)
                            and _is_valid_adj_candidate(lemma, sim_synset=sim)
                            and cls.is_cefr_compliant_distractor(lemma, clean_target)
                            and not _is_informal_or_slang_distractor(lemma)
                        ):
                            seen.add(lemma)
                            tier2_satellites.append(lemma)

                # Tier 3: Attribute coordinates (adjectives sharing the same abstract attribute, e.g. speed, scope, magnitude)
                attrs = s.get_related("attribute")
                if s.pos == "s":
                    for head in s.get_related("similar"):
                        attrs.extend(head.get_related("attribute"))
                for attr in attrs:
                    for att_adj in attr.get_related("attribute"):
                        for aw in att_adj.words():
                            lemma = aw.lemma().lower()
                            if (
                                lemma not in seen
                                and lemma not in global_synonyms
                                and " " not in lemma
                                and "_" not in lemma
                                and "-" not in lemma
                                and cls.is_exact_pedlex_headword(lemma)
                                and _pos_ok(lemma)
                                and _is_valid_adj_candidate(lemma)
                                and cls.is_cefr_compliant_distractor(lemma, clean_target)
                                and not _is_informal_or_slang_distractor(lemma)
                            ):
                                seen.add(lemma)
                                tier3_attributes.append(lemma)
                        for sim in att_adj.get_related("similar"):
                            for sw in sim.words():
                                lemma = sw.lemma().lower()
                                if (
                                    lemma not in seen
                                    and lemma not in global_synonyms
                                    and " " not in lemma
                                    and "_" not in lemma
                                    and "-" not in lemma
                                    and cls.is_exact_pedlex_headword(lemma)
                                    and _pos_ok(lemma)
                                    and cls.is_cefr_compliant_distractor(lemma, clean_target)
                                    and not _is_informal_or_slang_distractor(lemma)
                                ):
                                    seen.add(lemma)
                                    tier3_attributes.append(lemma)
                # Tier 3b: Relational Adjective Pertainym / Derivation Graph Traversal
                # Covers both denominal pertainyms (`adj.pert` like `doctoral`, `medical`, `musical`)
                # and deverbal/institutional relational adjectives (`regulatory`, `compensatory`, `descriptive`, `advisory`)
                # whose WordNet `derivation` links point to verbs (`pos == "v"`) or LDOCE `word_family` nouns/verbs.
                if len(tier2_satellites) + len(tier3_attributes) < target_count * 2:
                    pert_base_syns = []
                    pert_base_lemmas = []
                    for sn in s.senses():
                        for rel_sn in sn.get_related("pertainym") + sn.get_related("derivation"):
                            try:
                                rs = rel_sn.synset()
                                if rs and rs.pos in ("n", "v") and rs not in pert_base_syns:
                                    pert_base_syns.append(rs)
                                r_lem = rel_sn.word().lemma().lower()
                                r_pos = rs.pos if rs else None
                                if r_lem and r_pos in ("n", "v") and (r_lem, r_pos) not in pert_base_lemmas:
                                    pert_base_lemmas.append((r_lem, r_pos))
                            except Exception:
                                pass
                    for _b_lem, _b_pos in pert_base_lemmas:
                        if _b_pos == "v":
                            for _bs in wn.synsets(_b_lem, "v")[:3]:
                                if _bs not in pert_base_syns:
                                    pert_base_syns.append(_bs)
                    if not pert_base_syns:
                        _t_ent_wf = cls.get_ldoce_entry(clean_target) or {}
                        _wf_map = _t_ent_wf.get("word_family") or {}
                        for _wf_w in list(_wf_map.get("noun") or []) + list(_wf_map.get("verb") or []):
                            _wf_clean = str(_wf_w or "").strip().lower()
                            if _wf_clean and _wf_clean != clean_target:
                                for _rs in wn.synsets(_wf_clean, "n")[:2] + wn.synsets(_wf_clean, "v")[:2]:
                                    if _rs not in pert_base_syns:
                                        pert_base_syns.append(_rs)
                    sister_base_syns = []
                    for pns in pert_base_syns:
                        for hyp in pns.hypernyms():
                            if hyp.id in ("oewn-05844071-n", "oewn-00002137-n"):
                                continue
                            if hyp not in sister_base_syns:
                                sister_base_syns.append(hyp)
                            for coh in hyp.hyponyms()[:25]:
                                if coh not in sister_base_syns:
                                    sister_base_syns.append(coh)
                    _tier3b_cands: List[str] = []
                    for sns in sister_base_syns:
                        for n_sn in sns.senses():
                            for drv_sn in n_sn.get_related("derivation") + n_sn.get_related("pertainym"):
                                try:
                                    ds = drv_sn.synset()
                                    if not ds or ds.pos not in ("a", "s"):
                                        continue
                                    lemma = drv_sn.word().lemma().lower()
                                    if (
                                        lemma not in seen
                                        and lemma not in global_synonyms
                                        and not cls.are_same_word_family(lemma, clean_target)
                                        and " " not in lemma
                                        and "_" not in lemma
                                        and "-" not in lemma
                                        and cls.is_exact_pedlex_headword(lemma)
                                        and _pos_ok(lemma)
                                        and cls.is_cefr_compliant_distractor(lemma, clean_target)
                                        and not _is_informal_or_slang_distractor(lemma)
                                    ):
                                        _c_ent_3b = cls.get_ldoce_entry(lemma) or {}
                                        if (_c_ent_3b.get("pos") or "").lower() in ("noun", "verb", "adverb"):
                                            continue
                                        seen.add(lemma)
                                        _tier3b_cands.append(lemma)
                                except Exception:
                                    pass
                    if _tier3b_cands:
                        _rel_sfx = ("ory", "ary", "ive", "al", "ic", "ar", "ular", "ental")
                        _deverbal_sfx = ("ory", "ary", "ive")
                        _t_has_rel_sfx = clean_target.endswith(_rel_sfx)
                        _t_is_deverbal_sfx = clean_target.endswith(_deverbal_sfx)
                        _tier3b_cands.sort(
                            key=lambda w: (
                                0 if cls._common_suffix_len(clean_target, w) >= 3 else 1,
                                0 if (_t_is_deverbal_sfx and w.endswith(_deverbal_sfx)) else 1,
                                0 if (_t_has_rel_sfx and w.endswith(_rel_sfx)) else 1,
                                0
                                if (
                                    cls.is_exact_pedlex_headword(w)
                                    or int((cls.get_ldoce_entry(w) or {}).get("core_level") or 0) > 0
                                    or cls._lexicon_profile(w)[2] in ("A2", "B1", "B2")
                                )
                                else 1,
                            )
                        )
                        tier3_attributes.extend(_tier3b_cands)
            else:
                # Tier 2b/3r: Adverb Pertainym & Base-Adjective Bridge (`wn_pos == "r"`)
                # WordNet adverb synsets have 0 hypernyms/hyponyms; they connect to their base adjective
                # via `pertainym`/`derivation` (or regular `-ly` morphology). Traverse the base adjective's
                # antonyms and attribute/similar coordinates and project them back into attested `-ly` adverbs.
                if wn_pos == "r":
                    def _adj_to_adv_forms(adj_lem: str) -> List[str]:
                        a_l = adj_lem.strip().lower()
                        if not a_l or not a_l.isalpha():
                            return []
                        cands = [a_l + "ly"]
                        if a_l.endswith("y") and len(a_l) > 2:
                            cands.append(a_l[:-1] + "ily")
                        if a_l.endswith("le") and len(a_l) > 3:
                            cands.append(a_l[:-2] + "ly")
                        if a_l.endswith("ic"):
                            cands.append(a_l + "ally")
                        if a_l.endswith("ll"):
                            cands.append(a_l + "y")
                        return list(dict.fromkeys(cands))

                    base_adj_syns = []
                    for sn in s.senses():
                        for rel_sn in sn.get_related("pertainym") + sn.get_related("derivation"):
                            try:
                                rs = rel_sn.synset()
                                if rs and rs.pos in ("a", "s") and rs not in base_adj_syns:
                                    base_adj_syns.append(rs)
                            except Exception:
                                pass
                    if not base_adj_syns and clean_target.endswith("ly") and len(clean_target) > 4:
                        stem_cands = [clean_target[:-2], clean_target[:-2] + "e"]
                        if clean_target.endswith("ily"):
                            stem_cands.append(clean_target[:-3] + "y")
                        if clean_target.endswith("ally"):
                            stem_cands.append(clean_target[:-4])
                        for st_c in stem_cands:
                            for as_c in wn.synsets(st_c):
                                if as_c.pos in ("a", "s") and as_c not in base_adj_syns:
                                    base_adj_syns.append(as_c)
                            if base_adj_syns:
                                break
                    for b_adj in base_adj_syns[:3]:
                        # 1. Base-adjective antonyms projected to `-ly` adverbs -> `tier1_antonyms`
                        adj_ant_syns = list(b_adj.get_related("antonym"))
                        for b_sn in b_adj.senses():
                            for a_sn in b_sn.get_related("antonym"):
                                try:
                                    if a_sn.synset() and a_sn.synset() not in adj_ant_syns:
                                        adj_ant_syns.append(a_sn.synset())
                                except Exception:
                                    pass
                        if b_adj.pos == "s":
                            for h_adj in b_adj.get_related("similar"):
                                for h_sn in h_adj.senses():
                                    for a_sn in h_sn.get_related("antonym"):
                                        try:
                                            if a_sn.synset() and a_sn.synset() not in adj_ant_syns:
                                                adj_ant_syns.append(a_sn.synset())
                                        except Exception:
                                            pass
                        for ant_s in adj_ant_syns:
                            for aw in ant_s.words():
                                for adv_f in _adj_to_adv_forms(aw.lemma()):
                                    if (
                                        adv_f not in seen
                                        and adv_f not in global_synonyms
                                        and not cls.are_same_word_family(adv_f, clean_target)
                                        and (cls.is_exact_pedlex_headword(adv_f) or bool(wn.synsets(adv_f, "r")))
                                        and _pos_ok(adv_f)
                                        and _is_adv_class_compatible(adv_f)
                                        and cls.is_cefr_compliant_distractor(adv_f, clean_target)
                                        and not _is_informal_or_slang_distractor(adv_f)
                                    ):
                                        seen.add(adv_f)
                                        tier3_coordinates.append(adv_f)
                            for ant_sim in ant_s.get_related("similar")[:6]:
                                for asw in ant_sim.words():
                                    for adv_f in _adj_to_adv_forms(asw.lemma()):
                                        if (
                                            adv_f not in seen
                                            and adv_f not in global_synonyms
                                            and not cls.are_same_word_family(adv_f, clean_target)
                                            and (cls.is_exact_pedlex_headword(adv_f) or bool(wn.synsets(adv_f, "r")))
                                            and _pos_ok(adv_f)
                                            and _is_adv_class_compatible(adv_f)
                                            and cls.is_cefr_compliant_distractor(adv_f, clean_target)
                                            and not _is_informal_or_slang_distractor(adv_f)
                                        ):
                                            seen.add(adv_f)
                                            tier3_coordinates.append(adv_f)
                        # 2. Attribute coordinates projected to `-ly` adverbs -> `tier3_coordinates`
                        adj_attrs = list(b_adj.get_related("attribute"))
                        if b_adj.pos == "s":
                            for h_adj in b_adj.get_related("similar"):
                                adj_attrs.extend(h_adj.get_related("attribute"))
                        for attr_n in adj_attrs:
                            for att_adj in attr_n.get_related("attribute"):
                                if att_adj.id == b_adj.id:
                                    continue
                                for aw in att_adj.words():
                                    for adv_f in _adj_to_adv_forms(aw.lemma()):
                                        if (
                                            adv_f not in seen
                                            and adv_f not in global_synonyms
                                            and not cls.are_same_word_family(adv_f, clean_target)
                                            and (cls.is_exact_pedlex_headword(adv_f) or bool(wn.synsets(adv_f, "r")))
                                            and _pos_ok(adv_f)
                                            and _is_adv_class_compatible(adv_f)
                                            and cls.is_cefr_compliant_distractor(adv_f, clean_target)
                                            and not _is_informal_or_slang_distractor(adv_f)
                                        ):
                                            seen.add(adv_f)
                                            tier3_coordinates.append(adv_f)

                # Tier 2: Hyponyms (more specific concepts / troponyms)
                # Only harvest hyponyms from the locked target_synsets (already represented by `s in target_synsets`),
                # and for nouns skip hyponyms to prevent synonym-pile double-keys with semantic_fields.
                if wn_pos == "v":
                    for tok in re.findall(r"\b[a-z]{4,}\b", (s.definition() or "").lower()):
                        if tok not in cls._PARONYM_STOP_DEF_TOKS:
                            coord_domain_cues.add(tok)
                    for hypo in s.hyponyms():
                        for hw in hypo.words():
                            lemma = hw.lemma().lower()
                            if (
                                lemma not in seen
                                and lemma not in global_synonyms
                                and " " not in lemma
                                and "_" not in lemma
                                and "-" not in lemma
                                and cls.is_exact_pedlex_headword(lemma)
                                and not _is_primarily_noun_or_adj_for_verb(lemma)
                                and _pos_ok(lemma)
                                and cls.is_cefr_compliant_distractor(lemma, clean_target)
                                and not _is_informal_or_slang_distractor(lemma)
                            ):
                                seen.add(lemma)
                                tier2_hyponyms.append(lemma)
                    # SnappyWords/WordVis Verb Script Relations: entails & causes (same-event-script actions, never synonyms)
                    for rel_syn in s.get_related("entails") + s.get_related("causes"):
                        for rw in rel_syn.words():
                            lemma = rw.lemma().lower()
                            if (
                                lemma not in seen
                                and lemma not in global_synonyms
                                and " " not in lemma
                                and "_" not in lemma
                                and "-" not in lemma
                                and cls.is_exact_pedlex_headword(lemma)
                                and not _is_primarily_noun_or_adj_for_verb(lemma)
                                and _pos_ok(lemma)
                                and cls.is_cefr_compliant_distractor(lemma, clean_target)
                                and not _is_informal_or_slang_distractor(lemma)
                                and lemma not in ("say", "tell", "speak", "talk", "whisper", "shout", "reply", "state", "declare", "be", "have", "do", "make", "get")
                            ):
                                seen.add(lemma)
                                coord_hyper_overlap[lemma] = max(coord_hyper_overlap.get(lemma, 0), 2)
                                tier3_coordinates.append(lemma)
                # Helper to verify that a polysemous noun coordinate's top PedLex senses align with the WordNet sister branch & countability
                def _is_aligned_noun_coord(cand_lem: str, sis_syn: Optional[Any] = None, hyper_syn: Optional[Any] = None) -> bool:
                    if cls._is_collocational_partner(clean_target, cand_lem):
                        return False
                    c_ent_n = cls.get_ldoce_entry(cand_lem) or {}
                    c_senses_n = [
                        sn for sn in (c_ent_n.get("senses") or [])
                        if not sn.get("pos") or cls._pos_code(sn.get("pos")) == "n"
                    ] or (c_ent_n.get("senses") or [])
                    if not c_senses_n:
                        return True
                    # Countability & Number Symmetry Gate for noun coordinates:
                    # 1. Reject countable artifact homonyms (e.g. 'diaper', 'sheet', 'till', 'sliver', 'nap', 'duck')
                    #    whose top 2 PedLex noun senses do not attest [uncountable] when target is strictly uncountable.
                    # 2. Symmetric: Reject strictly [uncountable] mass nouns (e.g. 'adrenalin', 'afterbirth')
                    #    when target is strictly [countable].
                    # 3. Reject pluralia tantum [plural] nouns (e.g. 'banns') when clean_target is singular.
                    if target_strictly_uncountable:
                        top2_grams = " ".join(str(sn.get("grammar") or "").lower() for sn in c_senses_n[:2])
                        if "uncountable" not in top2_grams:
                            return False
                    elif target_strictly_countable:
                        top2_grams = " ".join(str(sn.get("grammar") or "").lower() for sn in c_senses_n[:2])
                        if "uncountable" in top2_grams and "countable" not in re.sub(r"\buncountable\b", "", top2_grams):
                            return False
                    if not clean_target.endswith("s") and cand_lem.endswith("s"):
                        g0_low = str(c_senses_n[0].get("grammar") or "").lower()
                        if "plural" in g0_low and "countable" not in re.sub(r"\buncountable\b", "", g0_low):
                            return False
                    c_wn_n = [cs for cs in wn.synsets(cand_lem, "n") if cs.lexfile()] or wn.synsets(cand_lem, "n")
                    cand_target_syn = sis_syn if (sis_syn and sis_syn.lexfile()) else (c_wn_n[0] if c_wn_n else None)
                    if c_wn_n:
                        cand_lf = cand_target_syn.lexfile() if cand_target_syn else c_wn_n[0].lexfile()
                        if s.lexfile() == "noun.person" and cand_lf != "noun.person":
                            return False
                        if s.lexfile() and s.lexfile() != "noun.person" and cand_lf == "noun.person":
                            return False
                        # Reject collective group nouns (e.g. 'staff') when target is not a group noun
                        if s.lexfile() and s.lexfile() != "noun.group" and (cand_lf == "noun.group" or (c_wn_n and c_wn_n[0].lexfile() == "noun.group")):
                            return False
                        # Auditory / Speech alignment gate: When target synset is sound/communication and context has auditory cues,
                        # coordinate must also have primary lexfile in sound/communication/event, blocking abstract attributes like 'capacity', 'diameter', 'lifestyle'.
                        if s.lexfile() in ("noun.communication", "noun.sound"):
                            if wsd_ctx.get("has_auditory_context") or (context_anchor and context_anchor.lower() in getattr(cls, "_AUDITORY_PREDICATES", set())):
                                if cand_lf not in ("noun.communication", "noun.sound", "noun.event"):
                                    return False
                                if cand_lf == "noun.event":
                                    cand_noun_defs = " ".join(str(sn.get("definition") or "").lower() for sn in c_senses_n)
                                    if not any(snd_w in cand_noun_defs for snd_w in ("sound", "noise", "audible", "loud", "faint", "listen", "ear")):
                                        return False
                        # Physical Token / Document / Label Affordance Gate:
                        # When target is a small paper token, label, sticker, ticket, or postal stamp,
                        # reject large shipping containers ('parcel', 'box', 'crate'), postal routing codes ('postcode', 'zipcode'),
                        # monetary fee amounts ('cost', 'price', 'fee', 'fare', 'charge', 'rate', 'dollar', 'cent'),
                        # and mathematical diagrams/charts ('graph', 'chart', 'diagram').
                        is_token_target = (
                            bool(locals().get("_material_genus_words", set()) & {"paper", "card", "cardboard"})
                            or (definition and any(tk in definition.lower() for tk in ("piece of paper", "small piece", "postage stamp", "label", "sticker", "ticket", "token")))
                        )
                        if is_token_target:
                            cand_noun_defs = " ".join(str(sn.get("definition") or "").lower() for sn in c_senses_n)
                            if any(c_box in cand_noun_defs for c_box in ("package", "parcel", "box", "container", "wrapped")):
                                return False
                            if any(c_code in cand_noun_defs or c_code in cand_lem for c_code in ("postcode", "zipcode", "zip code", "code")):
                                return False
                            if any(c_fee in cand_noun_defs for c_fee in ("unit of money", "currency", "amount of money", "price", "fee", "cost", "sum of money", "charge")):
                                return False
                            if any(c_diag in cand_noun_defs for c_diag in ("diagram", "drawing that uses", "sets of measurements", "mathematical", "quantity")):
                                return False
                            cand_all_lfs = {cs.lexfile() for cs in c_wn_n if cs.lexfile()}
                            if cand_all_lfs and not (cand_all_lfs & {"noun.artifact", "noun.object", "noun.communication"}):
                                return False
                        # Reject biological/anatomical coordinates (e.g. 'palate' under 'surface') when target is non-biological
                        _bio_lfs = ("noun.body", "noun.animal", "noun.plant")
                        if (
                            s.lexfile()
                            and s.lexfile() not in _bio_lfs
                            and not locals().get("is_bio_sample_def")
                            and (
                                (sis_syn is not None and sis_syn.lexfile() in _bio_lfs)
                                or (sis_syn is None and c_wn_n and c_wn_n[0].lexfile() in _bio_lfs)
                            )
                        ):
                            return False
                        # Reject metonymic building/container/artifact coordinates (e.g. 'room', 'suite', 'house', 'hall', 'floor')
                        # whose primary WordNet sense is concrete physical/location when target is a `noun.group` collective noun.
                        if s.lexfile() == "noun.group" and cand_lf in (
                            "noun.artifact", "noun.location", "noun.body",
                            "noun.substance", "noun.object", "noun.food", "noun.plant",
                        ):
                            return False
                    # Monosemous in PedLex and sharing primary WordNet lexfile -> aligned
                    # (Exclude broad `noun.person` and abstract ontology lexfiles `noun.state`, `noun.attribute`, `noun.cognition`, `noun.act`
                    # so abstract nouns must share domain cues/tokens with the target).
                    if (
                        len(c_senses_n) == 1
                        and s.lexfile()
                        and s.lexfile() not in ("noun.person", "noun.state", "noun.attribute", "noun.cognition", "noun.act")
                        and cand_target_syn
                        and cand_target_syn.lexfile() == s.lexfile()
                    ):
                        return True
                    if sis_syn is None or hyper_syn is None:
                        return True
                    _meta_stop = {
                        "someone", "somebody", "anyone", "anybody", "something", "anything",
                        "person", "people", "thing", "things", "place", "time", "part", "type",
                        "kind", "form", "amount", "number", "small", "large", "used", "make",
                        "made", "making", "taken", "order", "particular", "usually", "often",
                        "point", "period", "state", "situation", "condition", "fact", "case", "way", "level",
                    }
                    # Check if top-2 PedLex senses share domain tokens (with plural -s normalization) with sister synset / hypernym / target definition
                    prim_txt = re.sub(
                        r"\bthe\s+earth\b",
                        "",
                        " ".join(
                            " ".join([
                                str(sn.get("definition") or ""),
                                str(sn.get("signpost") or ""),
                                " ".join(sn.get("units") or []),
                            ])
                            for sn in c_senses_n[:2]
                        ).lower(),
                    )
                    raw_prim_toks = {
                        tok for tok in re.findall(r"\b[a-z]{3,}\b", prim_txt)
                        if tok not in cls._PARONYM_STOP_DEF_TOKS and tok not in cls._ANCHOR_STOPWORDS and tok not in _meta_stop and tok != cand_lem
                    }
                    def _stem_root(tok: str) -> str:
                        t = tok.lower()
                        for sfx in ("fulness", "lessness", "ability", "iveness", "ment", "ness", "ful", "less", "able", "ible", "ive", "ion", "ity", "ic", "al", "ly", "ing", "ed", "er", "or", "s"):
                            if t.endswith(sfx) and len(t) - len(sfx) >= 3:
                                return t[:-len(sfx)]
                        return t

                    prim_toks = set(raw_prim_toks) | {
                        tok[:-1] for tok in raw_prim_toks if tok.endswith("s") and len(tok) > 3
                    } | {_stem_root(tok) for tok in raw_prim_toks}
                    branch_txt = " ".join([
                        str(sis_syn.definition() or ""),
                        " ".join(sis_syn.examples() or []),
                        str(hyper_syn.definition() or ""),
                        " ".join(hw.lemma() for hw in hyper_syn.words()),
                        " ".join(ghw.lemma() for gh in hyper_syn.hypernyms() for ghw in gh.words()),
                    ]).lower()
                    raw_branch_toks = {
                        tok for tok in re.findall(r"\b[a-z]{3,}\b", branch_txt)
                        if tok not in cls._PARONYM_STOP_DEF_TOKS and tok not in cls._ANCHOR_STOPWORDS and tok not in _meta_stop and tok != cand_lem
                    } | ((coord_domain_cues - _meta_stop) - {cand_lem})
                    if definition:
                        raw_branch_toks |= ((def_tokens - _meta_stop) - {cand_lem})
                    branch_toks = set(raw_branch_toks) | {
                        tok[:-1] for tok in raw_branch_toks if tok.endswith("s") and len(tok) > 3
                    } | {_stem_root(tok) for tok in raw_branch_toks}
                    return bool(prim_toks & branch_toks)

                # Tier 3: Coordinate terms (sisters under same hypernym - Troponyms for verbs)
                for hyper in s.hypernyms():
                    if hasattr(hyper, "id") and hyper.id in cls._ABSTRACT_ONTOLOGY_HYPERNYMS:
                        continue
                    h_depth = hyper.min_depth() if hasattr(hyper, "min_depth") else 0
                    if wn_pos == "n":
                        if h_depth < 4:
                            continue
                        if h_depth == 4 and len(hyper.hyponyms()) > 50 and getattr(hyper, "lexfile", lambda: "")() in ("noun.state", "noun.Tops", "noun.act", "noun.attribute"):
                            continue
                    # Allow up to 200 hyponyms for specific mid/deep-level noun hypernyms (min_depth >= 4, e.g. container=166, fabric=176, metallic element=78)
                    if wn_pos == "n" and h_depth >= 4:
                        max_hypos = 200
                    else:
                        max_hypos = 85 if (len(s.hypernyms()) == 1 and not tier3_coordinates) else 50
                    if len(hyper.hyponyms()) > max_hypos:
                        continue
                    for hw in hyper.words():
                        for tok in re.findall(r"\b[a-z]{3,}\b", hw.lemma().lower()):
                            if tok not in cls._PARONYM_STOP_DEF_TOKS:
                                coord_domain_cues.add(tok)
                    for tok in re.findall(r"\b[a-z]{4,}\b", (hyper.definition() or "").lower()):
                        if tok not in cls._PARONYM_STOP_DEF_TOKS:
                            coord_domain_cues.add(tok)
                    for sis_c in hyper.hyponyms():
                        for sw_c in sis_c.words():
                            lem_c = sw_c.lemma().lower()
                            if lem_c.isalpha() and len(lem_c) >= 4:
                                coord_domain_cues.add(lem_c)
                    h_ov = 0
                    if definition:
                        h_txt = (hyper.definition() + " " + " ".join(hw.lemma() for hw in hyper.words())).lower()
                        h_ov = sum(1 for dt in def_tokens if dt in h_txt) * 2 + 1
                    sis_pool = list(hyper.hyponyms())
                    for sis in list(sis_pool):
                        # Unwrap multi-word or category intermediate nodes (e.g. 'auditory communication' -> 'utterance'/'speech', 'natural fiber' -> 'silk')
                        if (
                            wn_pos == "n"
                            and sis.id != s.id
                            and 0 < len(sis.hyponyms()) <= 20
                            and (
                                not any(" " not in sw.lemma() and "_" not in sw.lemma() and "-" not in sw.lemma() for sw in sis.words())
                                or any(sw.lemma() in ("marker", "label", "fastener", "covering", "document", "sheet", "ticket", "token", "speech", "utterance", "vocalization", "sound", "noise") for sw in sis.words())
                            )
                        ):
                            for sub in sis.hyponyms():
                                sis_pool.append(sub)
                                if (
                                    0 < len(sub.hyponyms()) <= 15
                                    and (
                                        not any(" " not in sw.lemma() and "_" not in sw.lemma() and "-" not in sw.lemma() for sw in sub.words())
                                        or any(sw.lemma() in ("label", "tag", "ticket", "speech", "utterance", "sound", "noise", "vocalization") for sw in sub.words())
                                    )
                                ):
                                    sis_pool.extend(sub.hyponyms())
                    for sis in sis_pool:
                        if sis.id == s.id:
                            continue
                        for sw in sis.words():
                            raw_lem = sw.lemma()
                            if wn_pos == "n" and (not raw_lem.islower() or len(raw_lem) < 3):
                                continue
                            lemma = raw_lem.lower()
                            if (
                                lemma not in seen
                                and lemma not in global_synonyms
                                and " " not in lemma
                                and "_" not in lemma
                                and "-" not in lemma
                                and cls.is_exact_pedlex_headword(lemma)
                                and _pos_ok(lemma)
                                and cls.is_cefr_compliant_distractor(lemma, clean_target)
                                and not _is_informal_or_slang_distractor(lemma)
                            ):
                                if wn_pos == "n" and (_is_primarily_adj_or_verb(lemma) or not cls.is_exact_pedlex_headword(lemma)):
                                    continue
                                if wn_pos == "n" and s.lexfile() == "noun.person":
                                    c_syns_p = wn.synsets(lemma, "n")
                                    if not c_syns_p or c_syns_p[0].lexfile() != "noun.person":
                                        continue
                                if wn_pos == "n" and not _is_aligned_noun_coord(lemma, sis, hyper):
                                    continue
                                if wn_pos == "v" and (_is_primarily_noun_or_adj_for_verb(lemma) or not cls.is_exact_pedlex_headword(lemma)):
                                    continue
                                # Verbs: Block speech/reporting verbs with clausal or double-object valency that break transitive substitution
                                if wn_pos == "v" and lemma in ("say", "tell", "speak", "talk", "whisper", "shout", "reply", "state", "declare"):
                                    continue
                                seen.add(lemma)
                                coord_hyper_overlap[lemma] = max(coord_hyper_overlap.get(lemma, 0), h_ov)
                                tier3_coordinates.append(lemma)
                # Tier 3.2: Co-Meronyms (fellow parts/members under the same holonym, e.g. petal -> sepal/stamen/pistil, roof -> wall/floor)
                if wn_pos == "n" and len(tier0_ldoce_thesaurus) + len(tier3_coordinates) < target_count * 2:
                    holo_pool = list(s.holonyms()) if hasattr(s, "holonyms") else (s.get_related("holonym_part") + s.get_related("holonym_member"))
                    for holo in holo_pool:
                        mero_list = list(holo.meronyms()) if hasattr(holo, "meronyms") else (holo.get_related("meronym_part") + holo.get_related("meronym_member"))
                        if not (1 < len(mero_list) <= 35):
                            continue
                        for hw in holo.words():
                            for tok in re.findall(r"\b[a-z]{3,}\b", hw.lemma().lower()):
                                if tok not in cls._PARONYM_STOP_DEF_TOKS:
                                    coord_domain_cues.add(tok)
                        for tok in re.findall(r"\b[a-z]{4,}\b", (holo.definition() or "").lower()):
                            if tok not in cls._PARONYM_STOP_DEF_TOKS:
                                coord_domain_cues.add(tok)
                        for co_mero in mero_list:
                            if co_mero.id == s.id:
                                continue
                            for mw in co_mero.words():
                                lemma = mw.lemma().lower()
                                if (
                                    lemma not in seen
                                    and lemma not in global_synonyms
                                    and " " not in lemma
                                    and "_" not in lemma
                                    and "-" not in lemma
                                    and cls.is_exact_pedlex_headword(lemma)
                                    and not _is_primarily_adj_or_verb(lemma)
                                    and _pos_ok(lemma)
                                    and cls.is_cefr_compliant_distractor(lemma, clean_target)
                                    and not _is_informal_or_slang_distractor(lemma)
                                ):
                                    seen.add(lemma)
                                    coord_hyper_overlap[lemma] = max(coord_hyper_overlap.get(lemma, 0), 1)
                                    tier3_coordinates.append(lemma)
                # Tier 3.5: Grand-hypernym coordinate terms (Grand-sisters under same grandparent)
                # First Defense: Extends candidate pool for nouns when immediate coordinates are sparse,
                # strictly constrained to the same WordNet lexfile and non-mega-bucket grandparents.
                if wn_pos == "n" and len(tier0_ldoce_thesaurus) + len(tier3_coordinates) < target_count * 2:
                    target_lf = s.lexfile()
                    for hyper in s.hypernyms():
                        # If direct coordinates are sparse (< target_count) and the direct hypernym is a specific
                        # concrete domain node (depth >= 5, e.g. ['soil', 'dirt'] for 'clay'), include non-synonym hypernym lemmas
                        if (
                            len(tier0_ldoce_thesaurus) + len(tier3_coordinates) < target_count
                            and hasattr(hyper, "min_depth")
                            and hyper.min_depth() >= 5
                        ):
                            for hw in hyper.words():
                                h_lem = hw.lemma().lower()
                                if (
                                    h_lem.isalpha()
                                    and len(h_lem) >= 3
                                    and h_lem not in seen
                                    and h_lem not in global_synonyms
                                    and cls.is_exact_pedlex_headword(h_lem)
                                    and not _is_primarily_adj_or_verb(h_lem)
                                    and _pos_ok(h_lem)
                                    and cls.is_cefr_compliant_distractor(h_lem, clean_target)
                                    and not _is_informal_or_slang_distractor(h_lem)
                                    and _is_aligned_noun_coord(h_lem, hyper, hyper)
                                ):
                                    seen.add(h_lem)
                                    coord_hyper_overlap[h_lem] = max(coord_hyper_overlap.get(h_lem, 0), 1)
                                    tier3_coordinates.append(h_lem)
                        for g_hyper in hyper.hypernyms():
                            if hasattr(g_hyper, "id") and g_hyper.id in cls._ABSTRACT_ONTOLOGY_HYPERNYMS:
                                continue
                            # Block upper-ontology root grand-hypernyms (depth <= 3 for substances/communications/artifacts so 'fuel' or 'symbol' at depth 4 is kept; depth <= 4 otherwise)
                            min_g_depth = 3 if target_lf in ("noun.substance", "noun.communication", "noun.artifact") else 4
                            if hasattr(g_hyper, "min_depth") and g_hyper.min_depth() <= min_g_depth:
                                continue
                            max_g_hypos = 65 if not tier3_coordinates else 35
                            if len(g_hyper.hyponyms()) > max_g_hypos:
                                continue
                            if (
                                len(tier0_ldoce_thesaurus) + len(tier3_coordinates) < target_count
                                and hasattr(g_hyper, "min_depth")
                                and g_hyper.min_depth() >= 5
                                and (not target_lf or g_hyper.lexfile() == target_lf)
                            ):
                                for ghw in g_hyper.words():
                                    gh_lem = ghw.lemma().lower()
                                    if (
                                        gh_lem.isalpha()
                                        and len(gh_lem) >= 3
                                        and gh_lem not in seen
                                        and gh_lem not in global_synonyms
                                        and cls.is_exact_pedlex_headword(gh_lem)
                                        and not _is_primarily_adj_or_verb(gh_lem)
                                        and _pos_ok(gh_lem)
                                        and cls.is_cefr_compliant_distractor(gh_lem, clean_target)
                                        and not _is_informal_or_slang_distractor(gh_lem)
                                        and _is_aligned_noun_coord(gh_lem, g_hyper, g_hyper)
                                    ):
                                        seen.add(gh_lem)
                                        coord_hyper_overlap[gh_lem] = max(coord_hyper_overlap.get(gh_lem, 0), 1)
                                        tier3_coordinates.append(gh_lem)
                            g_sis_pool = list(g_hyper.hyponyms())
                            unwrapped_g_sis = []
                            for g_sis in g_sis_pool:
                                if g_sis.id == hyper.id:
                                    continue
                                unwrapped_g_sis.append(g_sis)
                                # Unwrap intermediate taxonomic grouping nodes (e.g. 'marker' -> 'label' -> 'sticker'/'ticket', 'natural fiber' -> 'silk')
                                if (
                                    0 < len(g_sis.hyponyms()) <= 20
                                    and (
                                        not any(" " not in sw.lemma() and "_" not in sw.lemma() and "-" not in sw.lemma() for sw in g_sis.words())
                                        or any(sw.lemma() in ("marker", "label", "fastener", "covering", "document", "sheet", "ticket", "token", "speech", "utterance", "vocalization", "sound", "noise") for sw in g_sis.words())
                                    )
                                ):
                                    for sub in g_sis.hyponyms():
                                        unwrapped_g_sis.append(sub)
                                        if (
                                            0 < len(sub.hyponyms()) <= 15
                                            and (
                                                not any(" " not in sw.lemma() and "_" not in sw.lemma() and "-" not in sw.lemma() for sw in sub.words())
                                                or any(sw.lemma() in ("label", "tag", "ticket", "speech", "utterance", "sound", "noise", "vocalization") for sw in sub.words())
                                            )
                                        ):
                                            unwrapped_g_sis.extend(sub.hyponyms())
                            for sis in unwrapped_g_sis:
                                if target_lf and sis.lexfile() != target_lf:
                                    continue
                                for sw in sis.words():
                                    raw_lem = sw.lemma()
                                    if not raw_lem.islower() or len(raw_lem) < 3:
                                        continue
                                    lemma = raw_lem.lower()
                                    if (
                                        lemma not in seen
                                        and lemma not in global_synonyms
                                        and " " not in lemma
                                        and "_" not in lemma
                                        and "-" not in lemma
                                        and cls.is_exact_pedlex_headword(lemma)
                                        and _pos_ok(lemma)
                                        and cls.is_cefr_compliant_distractor(lemma, clean_target)
                                        and not _is_informal_or_slang_distractor(lemma)
                                    ):
                                        if _is_primarily_adj_or_verb(lemma) or not cls.is_exact_pedlex_headword(lemma):
                                            continue
                                        if s.lexfile() == "noun.person":
                                            c_syns_p = wn.synsets(lemma, "n")
                                            if not c_syns_p or c_syns_p[0].lexfile() != "noun.person":
                                                continue
                                        if not _is_aligned_noun_coord(lemma, sis, g_hyper):
                                            continue
                                        seen.add(lemma)
                                        coord_hyper_overlap.setdefault(lemma, 0)
                                        tier3_coordinates.append(lemma)
                # Tier 3.2b: Aristotelian Genus-Noun Taxonomic Bridge
                # When a noun's WordNet hypernym branch is sparse (< target_count) and its dictionary definition
                # follows the Aristotelian "a/an [modifier]* <genus_noun> in/of/about/..." structure (e.g., obituary ->
                # "an article in a newspaper..."), harvest direct single-word co-hyponyms of the genus noun in the same lexfile.
                if wn_pos == "n" and definition and len(tier0_ldoce_thesaurus) + len(tier3_coordinates) < target_count:
                    _m_genus = re.match(
                        r"^(?:(?:\[[^\]]+\]\s*)+)?(?:a|an|the)\s+"
                        r"(?:(?:small|large|short|long|brief|formal|official|public|special|particular|printed|written|spoken|musical|medical|scientific|legal|political|religious|traditional|modern|simple|basic)\s+)*"
                        r"([a-z]{4,})\s+(?:in|of|about|for|that|which|who|where|on|from|to|with|by|used)\b",
                        definition.strip().lower(),
                    )
                    if _m_genus:
                        _g_noun = _m_genus.group(1)
                        if _g_noun not in cls._PARONYM_STOP_DEF_TOKS and _g_noun not in cls._ANCHOR_STOPWORDS and _g_noun != clean_target:
                            _g_cands = []
                            for _g_idx, _g_syn in enumerate(wn.synsets(_g_noun, "n")):
                                if not _g_syn.lexfile():
                                    continue
                                if target_lfs_set and _g_syn.lexfile() not in target_lfs_set:
                                    continue
                                if hasattr(_g_syn, "min_depth") and _g_syn.min_depth() < 4:
                                    continue
                                _g_hypos = _g_syn.hyponyms()
                                if not (0 < len(_g_hypos) <= 50):
                                    continue
                                _g_def_toks = set(re.findall(r"\b[a-z]{4,}\b", (_g_syn.definition() or "").lower()))
                                _g_ov = len(_g_def_toks & def_tokens)
                                _g_cands.append((-_g_ov, _g_idx, _g_syn))
                            _g_cands.sort(key=lambda x: (x[0], x[1]))
                            for _, _, _g_syn in _g_cands[:1]:
                                for _gsis in _g_syn.hyponyms():
                                    if _gsis.id == s.id or (target_lfs_set and _gsis.lexfile() not in target_lfs_set):
                                        continue
                                    for _gsw in _gsis.words():
                                        _raw_glem = _gsw.lemma()
                                        if not _raw_glem.islower() or len(_raw_glem) < 3:
                                            continue
                                        _glem = _raw_glem.lower()
                                        if (
                                            _glem not in seen
                                            and _glem not in global_synonyms
                                            and " " not in _glem
                                            and "_" not in _glem
                                            and "-" not in _glem
                                            and cls.is_exact_pedlex_headword(_glem)
                                            and not _is_primarily_adj_or_verb(_glem)
                                            and _pos_ok(_glem)
                                            and cls.is_cefr_compliant_distractor(_glem, clean_target)
                                            and not _is_informal_or_slang_distractor(_glem)
                                            and _is_aligned_noun_coord(_glem, _gsis, _g_syn)
                                        ):
                                            seen.add(_glem)
                                            coord_hyper_overlap[_glem] = max(coord_hyper_overlap.get(_glem, 0), 1)
                                            tier3_coordinates.append(_glem)
                # Tier 3.3: PedLex `ldoce_sense_cue_index` Scenario/Material Co-Hyponym Tier
                # When a concrete/scenario noun sits under a singleton or sparse WordNet branch (e.g. 'stamp' under 'postage stamp',
                # 'ticket' under 'commercial document'), query `ldoce_sense_cue_index` for primary-sense nouns sharing >= 2 domain cues.
                _is_concrete_t = wn_pos == "n" and s.lexfile() in (
                    "noun.artifact", "noun.substance", "noun.communication",
                    "noun.possession", "noun.plant", "noun.food", "noun.object",
                )
                if _is_concrete_t and len(tier0_ldoce_thesaurus) + len(tier3_coordinates) < target_count * 2:
                    conn_cue = cls._ldoce_conn if cls._ensure_ldoce_conn() else None
                    if conn_cue is not None:
                        _cue_stop = {
                            "piece", "small", "large", "something", "someone", "used", "make", "made", "making",
                            "type", "kind", "form", "part", "place", "time", "person", "people", "thing",
                            "things", "usually", "often", "especially", "particular", "official", "amount",
                            "number", "group", "system", "area", "side", "front", "back", "surface", "edge",
                            "keep", "put", "take", "give", "show", "shows", "have", "having", "with", "from",
                            "into", "onto", "over", "under", "between", "through", "before", "after", "when",
                            "where", "which", "that", "their", "your", "other", "another", "many", "more",
                            "most", "some", "such", "very", "quite", "rather", "able", "good", "well", "high",
                            "long", "short", "thin", "thick", "flat", "round", "hard", "soft", "dark", "light",
                            "white", "black", "brown", "yellow", "green", "blue", "colour", "color", "shaped",
                            "you", "and", "the", "for", "out", "can", "has", "been", "are", "was", "were",
                            "his", "her", "its", "our", "who", "what", "how", "all", "any", "one", "two",
                            "not", "but", "second", "first", "last", "week", "year", "day", "open", "like", "got",
                            "about", "just", "recently", "already", "still", "even", "also", "only", "always", "never",
                            "taken", "tested", "examined", "order",
                        }
                        _t_cues: List[str] = []
                        if definition:
                            for _dt in def_tokens:
                                if _dt not in _cue_stop and len(_dt) >= 3 and _dt != clean_target:
                                    _t_cues.append(_dt)
                            if pedlex_signpost and pedlex_signpost not in _cue_stop:
                                _t_cues.append(pedlex_signpost)
                            for _pu in pedlex_units:
                                for _ptok in re.findall(r"\b[a-z]{3,}\b", _pu):
                                    if _ptok not in _cue_stop and _ptok != clean_target:
                                        _t_cues.append(_ptok)
                        for _wt in re.findall(r"\b[a-z]{4,}\b", (s.definition() or "").lower()):
                            if _wt not in _cue_stop and _wt != clean_target:
                                _t_cues.append(_wt)
                                coord_domain_cues.add(_wt)
                        try:
                            for ( _cw, ) in conn_cue.execute(
                                "SELECT cue_word FROM ldoce_sense_cue_index WHERE host_word = ? AND sense_idx = 0",
                                (clean_target,),
                            ).fetchall():
                                if _cw not in _cue_stop and len(_cw) >= 3 and _cw != clean_target:
                                    _t_cues.append(_cw)
                                    coord_domain_cues.add(_cw)
                        except Exception:
                            pass
                        _t_cues = list(dict.fromkeys(_t_cues))
                        if len(_t_cues) >= 2:
                            try:
                                _q_sql = (
                                    f"SELECT host_word, COUNT(DISTINCT cue_word) as cnt, SUM(weight) as wsum "
                                    f"FROM ldoce_sense_cue_index "
                                    f"WHERE sense_idx = 0 AND cue_word IN ({','.join(['?'] * len(_t_cues))}) "
                                    f"AND host_word != ? AND host_word NOT LIKE '% %' AND host_word NOT LIKE '%-%' "
                                    f"GROUP BY host_word HAVING cnt >= 2 "
                                    f"ORDER BY cnt DESC, wsum DESC LIMIT 35"
                                )
                                _cue_rows = conn_cue.execute(_q_sql, _t_cues + [clean_target]).fetchall()
                            except Exception:
                                _cue_rows = []
                            _allowed_cue_lfs = set(target_lfs_set)
                            if _allowed_cue_lfs & {"noun.communication", "noun.artifact", "noun.possession", "noun.group"}:
                                _allowed_cue_lfs |= {"noun.communication", "noun.artifact", "noun.possession"}
                            if _allowed_cue_lfs & {"noun.state", "noun.feeling", "noun.attribute", "noun.act", "noun.event"}:
                                _allowed_cue_lfs |= {"noun.state", "noun.feeling", "noun.attribute", "noun.act", "noun.event", "noun.cognition"}
                            _wn_coords_enough = len(tier3_coordinates) >= target_count
                            for _hw, _cnt, _wsum in _cue_rows:
                                _lem = str(_hw or "").strip().lower()
                                if (
                                    not _lem.isalpha()
                                    or len(_lem) < 3
                                    or _lem in seen
                                    or _lem in global_synonyms
                                    or (_is_concrete_t and _lem.endswith(("ing", "tion", "sion", "ment", "ness", "ity")))
                                    or not cls.is_exact_pedlex_headword(_lem)
                                    or _is_primarily_adj_or_verb(_lem)
                                    or not _pos_ok(_lem)
                                    or not cls.is_cefr_compliant_distractor(_lem, clean_target)
                                    or _is_informal_or_slang_distractor(_lem)
                                    or not _is_aligned_noun_coord(_lem)
                                ):
                                    continue
                                _h_ent = cls.get_ldoce_entry(_lem) or {}
                                if cls._pos_code(_h_ent.get("pos") or "") != "n":
                                    continue
                                if (
                                    not cls.is_exact_pedlex_headword(_lem)
                                    and int(_h_ent.get("core_level") or 0) == 0
                                    and not any(sn.get("examples") for sn in (_h_ent.get("senses") or []))
                                ):
                                    continue
                                _c_syns_cue = wn.synsets(_lem, "n")
                                if s.lexfile() == "noun.person":
                                    if not _c_syns_cue or _c_syns_cue[0].lexfile() != "noun.person":
                                        continue
                                elif _c_syns_cue and _c_syns_cue[0].lexfile() == "noun.person":
                                    continue
                                if _allowed_cue_lfs and (
                                    not _c_syns_cue or _c_syns_cue[0].lexfile() not in _allowed_cue_lfs
                                ):
                                    continue
                                seen.add(_lem)
                                if _wn_coords_enough:
                                    coord_hyper_overlap.setdefault(_lem, 0)
                                else:
                                    coord_hyper_overlap[_lem] = max(coord_hyper_overlap.get(_lem, 0), int(_cnt))
                                tier3_coordinates.append(_lem)

        # Tier 3.35: Pustejovsky Qualia Scenario Lifecycle Verb Bridge (for sparse WordNet verb branches like `enroll`)
        if (
            wn_pos == "v"
            and definition
            and len(tier0_ldoce_thesaurus) + len(tier2_hyponyms) + len(tier3_coordinates) < target_count * 2
        ):
            _qualia_peers = cls._get_verb_qualia_scenario_peers(
                clean_target,
                definition=definition,
                quote=quote,
                context_anchor=context_anchor,
                anchor_type=anchor_type,
            )
            for _qv, _qinfo in sorted(_qualia_peers.items(), key=lambda kv: (-kv[1]["score"], kv[0])):
                if (
                    _qv in seen
                    or not _qv.isalpha()
                    or not cls.is_exact_pedlex_headword(_qv)
                    or _is_primarily_noun_or_adj_for_verb(_qv)
                    or not _pos_ok(_qv)
                    or not cls.is_cefr_compliant_distractor(_qv, clean_target)
                    or _is_informal_or_slang_distractor(_qv)
                ):
                    continue
                if _qv in global_synonyms:
                    _has_slot_clash, _ = cls.evaluate_syntactic_slot_clash(
                        clean_target,
                        _qv,
                        anchor=context_anchor,
                        anchor_type=anchor_type,
                        pos=pos,
                        quote=quote,
                    )
                    if not _has_slot_clash:
                        continue
                seen.add(_qv)
                coord_hyper_overlap[_qv] = max(coord_hyper_overlap.get(_qv, 0), int(_qinfo["score"]))
                tier3_coordinates.append(_qv)

        # Tier 3.4: Orthogonal-Domain Collective Noun Peer Pool (`_COLLECTIVE_NOUN_ONTOLOGY`)
        # For collective nouns (human role collectives, animal collectives, vessel/batch collectives),
        # ban co-synonyms in the same subgroup and inject orthogonal subgroup heads from the same macro class.
        _is_collective_noun_target = False
        if wn_pos == "n":
            _coll_macro: Optional[str] = None
            _coll_own_sub: Tuple[str, ...] = ()
            _coll_key = clean_target
            _coll_lem = (cls.lemma_of(clean_target) or clean_target).strip().lower()
            for _cand_key in (clean_target, _coll_lem):
                for _m_cat, _sub_list in cls._COLLECTIVE_NOUN_ONTOLOGY.items():
                    for _s_grp in _sub_list:
                        if _cand_key in _s_grp:
                            _coll_macro = _m_cat
                            _coll_own_sub = _s_grp
                            _coll_key = _cand_key
                            break
                    if _coll_macro:
                        break
                if _coll_macro:
                    break
            if _coll_macro:
                _def_low_coll = (definition or "").strip().lower()
                if _coll_macro == "partitive_measure":
                    _part_def_cues = {
                        "piece", "mass", "amount", "quantity", "line", "drop",
                        "grain", "slice", "sheet", "strip", "strand", "butter",
                        "coal", "smoke", "water", "paper", "hair", "salt",
                    }
                    _is_collective_noun_target = (
                        not _def_low_coll
                        or bool(set(re.findall(r"\b[a-z]{3,}\b", _def_low_coll)) & _part_def_cues)
                    )
                else:
                    _non_coll_prefixes = (
                        "a natural ability", "a long thick stick", "a hard cover", "a flat piece",
                        "a small paper", "a large bag", "a thin flat", "a narrow piece", "a mould", "a mold",
                    )
                    _coll_def_cues = {
                        "people", "person", "workers", "employees", "teachers", "actors", "performers",
                        "musicians", "singers", "sailors", "officers", "soldiers", "customers", "members",
                        "priests", "leaders", "group", "crowd", "organization", "department", "university",
                        "college", "school", "ship", "ships", "plane", "aircraft", "play", "film", "movie",
                        "theatre", "theater", "court", "judge", "decide", "birds", "sheep", "goats", "animals",
                        "cows", "cattle", "wolves", "dogs", "insects", "bees", "ants", "fish", "chickens",
                        "hens", "vehicles", "boats", "things", "items", "objects", "flowers", "keys",
                    }
                    if _def_low_coll:
                        _def_coll_toks = set(re.findall(r"\b[a-z]{3,}\b", _def_low_coll))
                        _is_collective_noun_target = bool(_def_coll_toks & _coll_def_cues) and not _def_low_coll.startswith(_non_coll_prefixes)
                    else:
                        _is_collective_noun_target = bool(not target_synsets or target_synsets[0].lexfile() == "noun.group")
                if _is_collective_noun_target:
                    global_synonyms.update(_coll_own_sub)
                    # Remove orthogonal collective-noun subgroup members that Oxford Writer's Thesaurus
                    # or broad secondary WordNet synsets (e.g. `staff`/`faculty`) lumped into `global_synonyms`.
                    for _other_grp in cls._COLLECTIVE_NOUN_ONTOLOGY[_coll_macro]:
                        if _other_grp == _coll_own_sub:
                            continue
                        for _orth_w in _other_grp:
                            global_synonyms.discard(_orth_w)
                    tier1_synonyms = [w for w in tier1_synonyms if w not in global_synonyms]
                    tier3_coordinates = [w for w in tier3_coordinates if w not in global_synonyms]
                    for _grp_rank, _other_grp in enumerate(cls._COLLECTIVE_NOUN_ONTOLOGY[_coll_macro]):
                        if _other_grp == _coll_own_sub:
                            continue
                        _sorted_grp = sorted(
                            _other_grp,
                            key=lambda _w: cls.distractor_familiarity_key(_w, _coll_key)[0],
                        )
                        for _peer_w in _sorted_grp:
                            if (
                                _peer_w not in (clean_target, _coll_key)
                                and _peer_w not in global_synonyms
                                and _peer_w not in exclude_words
                                and cls.is_cefr_compliant_distractor(_peer_w, _coll_key)
                            ):
                                if _peer_w not in seen:
                                    seen.add(_peer_w)
                                    tier3_coordinates.append(_peer_w)
                                coord_hyper_overlap[_peer_w] = max(coord_hyper_overlap.get(_peer_w, 0), 35 - _grp_rank)
                                break

        # Sort tier3_coordinates by hypernym domain overlap, primary-sense domain alignment, PedLex richness, and core B1/B2 CEFR proximity
        # (cap target reference rank at B2=4 so C2-rated targets like 'slump' or 'motel' do not prefer obscure C2 words over B1/B2 peers)
        if tier2_hyponyms or tier3_coordinates or wn_pos == "n":
            t_lvl_str = cls._lexicon_profile(clean_target)[2] or "B1"
            t_rank = min(cls.CEFR_ORDER.get(t_lvl_str, 3), 4)
            t_float = cls._calibrated_word_cefr_float(clean_target, float(cls.CEFR_ORDER.get(t_lvl_str, 3)))
            p_code_coord = {"n": "n", "v": "v", "a": "adj", "r": "adv"}.get(wn_pos or "n", "n")

            def _coord_sort_key(cand_w: str) -> Tuple[int, int, int, int, int, int, int, int, int, int]:
                c_ent = cls.get_ldoce_entry(cand_w) or {}
                c_senses = c_ent.get("senses") or []
                pos_senses = [sn for sn in c_senses if not sn.get("pos") or cls._pos_code(sn.get("pos")) == p_code_coord] or c_senses
                has_ex = any(sn.get("examples") for sn in pos_senses)
                countability_mismatch = 0
                if wn_pos == "n" and pos_senses:
                    c_g0 = str(pos_senses[0].get("grammar") or "").lower()
                    if target_strictly_countable and "uncountable" in c_g0 and "countable" not in re.sub(r"\buncountable\b", "", c_g0):
                        countability_mismatch = 1
                    elif target_strictly_uncountable and "uncountable" not in c_g0:
                        countability_mismatch = 1
                prim_aligned = False
                if pos_senses and coord_domain_cues:
                    prim_def = str(pos_senses[0].get("definition") or "").lower()
                    prim_toks = set(re.findall(r"\b[a-z]{3,}\b", prim_def)) - {cand_w}
                    if prim_toks & (coord_domain_cues - {cand_w}) and len(prim_toks) >= 2:
                        prim_aligned = True
                if not prim_aligned and target_lfs_set:
                    c_wn = wn.synsets(cand_w, wn_pos)
                    if c_wn and c_wn[0].lexfile() in target_lfs_set:
                        prim_aligned = True
                if not prim_aligned and _is_collective_noun_target and coord_hyper_overlap.get(cand_w, 0) >= 30:
                    prim_aligned = True
                c_lvl_raw = cls._lexicon_profile(cand_w)[2]
                c_lvl = c_lvl_raw or "C1"
                c_rank = cls.CEFR_ORDER.get(c_lvl, 5)
                c_float = cls._calibrated_word_cefr_float(cand_w, float(c_rank))
                diff_overshoot = 1 if (c_float > t_float + 0.6) else 0
                has_ldoce_core = 0 if int(c_ent.get("core_level") or 0) > 0 else 1
                is_curated_peer = 0 if coord_hyper_overlap.get(cand_w, 0) >= 20 else 1
                is_non_core = 0 if (cls.is_exact_pedlex_headword(cand_w) or has_ldoce_core == 0 or (c_lvl_raw in ("A1", "A2", "B1", "B2") and diff_overshoot == 0)) else 1
                gerund_mismatch = 1 if (wn_pos == "n" and cand_w.endswith("ing") and not clean_target.endswith("ing")) else 0
                return (
                    gerund_mismatch,
                    countability_mismatch,
                    0 if prim_aligned else 1,
                    is_curated_peer,
                    diff_overshoot,
                    has_ldoce_core,
                    is_non_core,
                    -coord_hyper_overlap.get(cand_w, 0),
                    0 if has_ex else 1,
                    abs(c_rank - t_rank),
                    1 if c_rank >= 6 else 0,
                )
            if tier2_hyponyms:
                tier2_hyponyms.sort(key=_coord_sort_key)
            if tier3_coordinates:
                tier3_coordinates.sort(key=_coord_sort_key)

        # Candidate prioritization: PedLex Thesaurus & Activators are primary (Tier 0); WordNet is secondary/fallback
        if _slot_tpl and len(tier0_phrase_slot_peers) >= target_count:
            # Bound-phrase slot items (e.g. `in ____` for `in advance`) must not bleed free-word
            # LDOCE thesaurus peers from unrelated senses (e.g. `discovery`/`research`).
            tier0_ldoce_thesaurus = []
        tier0_combined = tier0_phrase_slot_peers + tier0_ldoce_thesaurus + tier0_oxford_topics
        if wn_pos == "v":
            antonym_candidates = [
                ant for ant in sense_antonyms
                if ant != clean_target
                and not cls.is_morphological_negation_pair(clean_target, ant)
                and cls.is_cefr_compliant_distractor(ant, clean_target)
            ]
            if cls.is_object_experiencer_psych_verb(clean_target):
                _raw_pv = [
                    pv for pv in cls._get_psych_domain_pools().get("verb", [])
                    if pv != clean_target
                    and pv not in exclude_words
                    and cls.is_cefr_compliant_distractor(pv, clean_target)
                ]
                _pv_off = (zlib.crc32(clean_target.encode("utf-8")) % len(_raw_pv)) if _raw_pv else 0
                tier0_psych_verbs = _raw_pv[_pv_off:] + _raw_pv[:_pv_off]
                candidates = (
                    tier0_phrase_slot_peers
                    + antonym_candidates
                    + tier0_psych_verbs
                    + tier0_ldoce_thesaurus
                    + tier0_oxford_topics
                    + tier2_hyponyms
                    + tier3_coordinates
                    + tier0_orthographic_confusables[:1]
                )
            else:
                candidates = tier0_combined + tier2_hyponyms + tier3_coordinates + antonym_candidates + tier0_orthographic_confusables[:1]
        elif wn_pos == "a":
            # For adjectives: retain satellite_synonyms first to satisfy existing fine-grained satellite tests,
            # then inject PedLex thesaurus peers, compliant antonyms, followed by attribute coordinates.
            antonym_candidates = [
                ant for ant in sense_antonyms
                if ant != clean_target
                and not cls.is_morphological_negation_pair(clean_target, ant)
                and cls.is_cefr_compliant_distractor(ant, clean_target)
            ]
            _is_ed_psych = bool(clean_target.endswith("ed") and cls._psych_verb_lemma_from_ed_adj(clean_target))
            _is_ing_psych = bool(clean_target.endswith("ing") and cls._psych_verb_lemma_from_ing_adj(clean_target))
            if _is_ed_psych or _is_ing_psych:
                _pool_key = "ed_adj" if _is_ed_psych else "ing_adj"
                _raw_pa = [
                    pa for pa in cls._get_psych_domain_pools().get(_pool_key, [])
                    if pa != clean_target
                    and pa not in exclude_words
                    and cls.is_cefr_compliant_distractor(pa, clean_target)
                ]
                _pa_off = (zlib.crc32(clean_target.encode("utf-8")) % len(_raw_pa)) if _raw_pa else 0
                tier0_psych_adjs = _raw_pa[_pa_off:] + _raw_pa[:_pa_off]
                candidates = (
                    tier0_phrase_slot_peers
                    + antonym_candidates
                    + tier0_psych_adjs
                    + tier0_ldoce_thesaurus
                    + tier0_oxford_topics
                    + tier2_satellites
                    + tier3_attributes
                    + tier1_synonyms
                    + tier0_orthographic_confusables[:1]
                )
            elif len(tier0_compound_adj_peers) >= target_count:
                candidates = tier0_compound_adj_peers + tier2_satellites + tier0_combined + antonym_candidates + tier3_attributes + tier1_synonyms + tier0_orthographic_confusables[:1]
            else:
                candidates = tier0_compound_adj_peers + tier2_satellites + tier0_combined + antonym_candidates + tier3_attributes + tier1_synonyms + tier0_orthographic_confusables[:1]
            # Preposition valency cloze (): prioritize academic adjectives governing DIFFERENT prepositions
            if anchor_type == "prep" and context_anchor and not (
                clean_target.endswith("ed") and context_anchor.strip().lower() in ("by", "with")
            ) and not (_is_ed_psych or _is_ing_psych):
                clean_anchor = context_anchor.strip().lower()
                valency_candidates = []
                for p, adjs in cls._ADJ_PREP_VALENCY_MAP.items():
                    if p != clean_anchor:
                        for a in adjs:
                            if a != clean_target and a not in exclude_words and cls.is_cefr_compliant_distractor(a, clean_target):
                                valency_candidates.append(a)
                # Prioritize curated LDOCE/Oxford peers and distinct-preposition valency peers before WordNet satellites
                candidates = tier0_combined + antonym_candidates + valency_candidates + tier2_satellites + tier3_attributes + tier1_synonyms + tier0_orthographic_confusables[:1]
            if clean_target.endswith("ed") and not _is_ed_psych:
                tier0_orthographic_confusables = [
                    c for c in tier0_orthographic_confusables
                    if not (c.endswith("ed") and cls._psych_verb_lemma_from_ed_adj(c))
                ]
                candidates = [
                    c for c in candidates
                    if not (c.endswith("ed") and cls._psych_verb_lemma_from_ed_adj(c))
                ]
        elif wn_pos == "n":
            extra_noun_ants = [
                a for a in sense_antonyms[1:]
                if not cls.is_morphological_negation_pair(clean_target, a)
                and cls.is_cefr_compliant_distractor(a, clean_target)
                and not _is_informal_or_slang_distractor(a)
            ]
            tier0_noun_semantic = tier0_phrase_slot_peers + tier0_ldoce_thesaurus + tier0_oxford_topics
            if _is_collective_noun_target:
                candidates = tier0_compound_noun_peers + tier3_coordinates + tier0_noun_semantic + tier2_hyponyms + tier1_synonyms + extra_noun_ants + tier0_orthographic_confusables
            else:
                candidates = tier0_compound_noun_peers + tier0_noun_semantic + tier1_synonyms + tier2_hyponyms + tier3_coordinates + extra_noun_ants + tier0_orthographic_confusables
        elif wn_pos == "r":
            candidates = (
                tier0_phrase_slot_peers
                + tier0_adv_functional_peers
                + tier0_adv_derived_peers
                + tier0_ldoce_thesaurus
                + tier0_oxford_topics
                + tier1_synonyms
                + tier2_hyponyms
                + tier3_coordinates
                + tier0_orthographic_confusables[:1]
            )
        else:
            candidates = tier0_combined + tier1_synonyms + tier2_hyponyms + tier3_coordinates + tier0_orthographic_confusables[:1]

        return {
            "tier0_phrase_slot_peers": tier0_phrase_slot_peers,
            "tier0_compound_adj_peers": tier0_compound_adj_peers,
            "tier0_compound_noun_peers": tier0_compound_noun_peers,
            "tier0_adv_functional_peers": tier0_adv_functional_peers,
            "tier0_adv_derived_peers": tier0_adv_derived_peers,
            "tier0_ldoce_thesaurus": tier0_ldoce_thesaurus,
            "tier0_oxford_topics": tier0_oxford_topics,
            "tier0_orthographic_confusables": tier0_orthographic_confusables,
            "tier1_synonyms": tier1_synonyms,
            "tier2_hyponyms": tier2_hyponyms,
            "tier2_satellites": tier2_satellites,
            "tier3_attributes": tier3_attributes,
            "tier3_coordinates": tier3_coordinates,
            "candidates": candidates,
            "sense_antonyms": sense_antonyms,
            "_is_collective_noun_target": _is_collective_noun_target,
            "_is_aligned_noun_coord": _is_aligned_noun_coord,
            "_coord_sort_key": _coord_sort_key,
        }
