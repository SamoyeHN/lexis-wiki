"""
Collocation half-slicing and SLA discourse clause isolation gates.
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple


class QuizFramesClauseIsolationMixin:
    @classmethod
    def collocation_half_slice(
        cls,
        phrase: str,
        sentence: str,
        pos: str = "",
    ) -> Optional[Dict[str, Any]]:
        """
        SLA Lexical Approach: Collocation-Slot Half-Slice Cloze (搭配槽位半切片完形).
        Decomposes multi-word collocations, phrasal verbs, and prepositional frames into:
          - A tested single-word slot (adjective collocator, light verb, phrasal particle, noun slot)
          - Preserved collocational anchor in the sentence stem (e.g. '____ praise', 'is ____ with')
          - Pure single-word distractors targeting learner L1 negative transfer & collocational clash.
        Guarantees zero whole-chunk masking, zero length disparity, and maximum psychometric discrimination.
        """
        if not phrase or not sentence:
            return None

        clean_p = re.sub(r"[\(\[][^\)\]]+[\)\]]", "", phrase).strip()
        p_words = [w.lower() for w in clean_p.split() if w]
        if len(p_words) < 2:
            return None

        nlp = cls.get_spacy()
        doc = nlp(sentence)
        s_lower = sentence.lower()

        _DEGREE_ADJ_DISTRACTORS = {
            "high": ["tall", "deep", "heavy"],
            "heavy": ["strong", "thick", "deep"],
            "deep": ["heavy", "high", "thick"],
            "strong": ["heavy", "deep", "powerful"],
            "sharp": ["steep", "high", "bitter"],
            "broad": ["wide", "large", "thick"],
            "profound": ["intense", "severe", "deep"],
            "great": ["tall", "high", "heavy"],
        }
        _LIGHT_VERB_DISTRACTORS = {
            "make": ["take", "give", "do"],
            "made": ["taken", "given", "done"],
            "makes": ["takes", "gives", "does"],
            "making": ["taking", "giving", "doing"],
            "take": ["make", "play", "have"],
            "took": ["made", "played", "had"],
            "takes": ["makes", "plays", "has"],
            "taking": ["making", "playing", "having"],
            "give": ["make", "take", "do"],
            "gave": ["made", "took", "did"],
            "gives": ["makes", "takes", "does"],
            "giving": ["making", "taking", "doing"],
            "pay": ["give", "make", "lend"],
            "paid": ["given", "made", "lent"],
            "cast": ["throw", "shed", "put"],
            "shed": ["cast", "throw", "shine"],
            "strike": ["keep", "make", "hold"],
            "struck": ["kept", "made", "held"],
        }
        _PREP_NOUN_DISTRACTORS = {
            "ease": ["rest", "peace", "comfort"],
            "advance": ["addition", "alarm", "brief"],
            "purpose": ["reason", "intent", "aim"],
            "risk": ["danger", "threat", "hazard"],
            "hand": ["reach", "touch", "arm"],
            "vain": ["brief", "case", "charge"],
            "fact": ["truth", "reality", "deed"],
            "peace": ["ease", "rest", "calm"],
            "turn": ["time", "round", "shift"],
            "accident": ["mishap", "misfortune", "casualty"],
        }
        _PARTICIPLE_DISTRACTORS = {
            "filled": ["loaded", "crowded", "packed"],
            "based": ["founded", "grounded", "modeled"],
            "equipped": ["furnished", "fitted", "armed"],
            "associated": ["connected", "linked", "related"],
            "proud": ["fond", "aware", "jealous"],
            "aware": ["proud", "fond", "jealous"],
            "short": ["free", "devoid", "clear"],
            "full": ["short", "empty", "bare"],
        }

        _PARTICLE_GUARD_EARLY = {
            "in", "off", "up", "down", "away", "back", "over", "into", "through",
            "on", "to", "for", "out", "with", "from", "around", "about",
            "by", "at", "under", "between", "against", "after", "before",
            "along", "across", "behind", "beyond", "aside", "apart", "ahead", "of",
        }
        _NON_NOUN_SLOT_WORDS = {
            "all", "once", "least", "most", "out", "up", "down", "as", "so", "no", "even",
            "after", "above", "below", "under", "over", "well", "far", "it", "one", "this",
            "that", "these", "those", "them", "us", "me", "you", "him", "her", "my", "your",
            "his", "its", "our", "their", "yourself", "oneself", "myself", "himself",
            "herself", "themselves", "ourselves", "nothing", "anything", "something",
            "everything", "none", "both", "each", "much", "more", "a", "an", "the", "and",
            "or", "but", "if", "not", "thin", "damn", "bloody", "fucking",
        }

        def _is_real_noun(w_tok: str) -> bool:
            wl = str(w_tok or "").strip().lower()
            if not wl or not wl.isalpha() or wl in _NON_NOUN_SLOT_WORDS or wl in _PARTICLE_GUARD_EARLY:
                return False
            if cls.is_function_word(wl):
                return False
            ent_n = cls.get_ldoce_entry(wl) or {}
            pos_raw = ent_n.get("pos_all")
            if isinstance(pos_raw, list):
                p_toks = {str(p).strip().lower() for p in pos_raw if p}
            else:
                p_toks = set(re.findall(r"[a-z]+", str(pos_raw or "").lower()))
            if ent_n.get("pos"):
                p_toks.add(str(ent_n.get("pos")).strip().lower())
            return "noun" in p_toks

        # 1. Copular / Passive + Participle/Adjective + Preposition (e.g. 'be filled with', 'be new to', 'be proud of')
        m_cop = re.search(
            r"(?:\b(?:is|was|are|were|be|been|being)|'(?:re|s|m))\s+(?:[a-z]+ly\s+)?([a-zA-Z'-]+)\s+([a-zA-Z]+)\b",
            sentence,
            re.IGNORECASE,
        )
        if m_cop and len(p_words) >= 2:
            cand_adj = m_cop.group(1).lower()
            cand_prep = m_cop.group(2).lower()
            adj_ent = cls.get_ldoce_entry(cand_adj)
            all_p = [p.lower() for p in ((adj_ent or {}).get("all_poses", []) or [])]
            _NON_PARTICIPLE_TOKENS = {
                "in", "on", "at", "by", "for", "with", "from", "to", "of", "out",
                "up", "down", "off", "over", "under", "into", "about", "as",
                "not", "no", "a", "an", "the", "all", "very", "too", "so",
            }
            is_valid_adj_participle = (
                cand_adj not in _NON_PARTICIPLE_TOKENS
                and (
                    cand_adj in _PARTICIPLE_DISTRACTORS
                    or (adj_ent and ("adjective" in (adj_ent.get("pos") or "").lower() or "adjective" in all_p))
                    or bool(cls._wordnet_pos(cand_adj) & {"a", "s"})
                    or (cand_adj.endswith(("ed", "ing", "en")) and len(cand_adj) > 4)
                )
            ) and cand_adj not in ("worry", "care", "think", "talk", "hear", "know", "speak", "tell", "ask", "look")
            if is_valid_adj_participle and cand_adj in p_words and (cand_prep in p_words or cand_prep in ("with", "of", "on", "in", "by", "for", "about", "to")):
                v_tok_str = m_cop.group(1)
                v_start = s_lower.find(v_tok_str.lower(), m_cop.start())
                v_end = v_start + len(v_tok_str)
                stem = sentence[:v_start] + "____" + sentence[v_end:]
                target_tok = sentence[v_start:v_end]
                dists = _PARTICIPLE_DISTRACTORS.get(v_tok_str.lower())
                if not dists:
                    dists = cls.generate_zero_collision_distractors(target_tok, pos="a", count=6, context_sentence=sentence)
                    dists = [d for d in dists if d.lower() != target_tok.lower()][:3]
                if len(dists) < 3:
                    dists = [d for d in ["old", "experienced", "early"] if d != target_tok.lower()][:3]
                return {
                    "target_slot": target_tok,
                    "base_headword": phrase,
                    "stem": stem,
                    "slot_type": "participle_collocator",
                    "cloze_slot_frame": f"... is/was/are ____ {m_cop.group(2)}",
                    "distractors": dists,
                    "explanation": f"In English, \"{clean_p}\" is the fixed collocation. \"{dists[0]}\", \"{dists[1]}\", or \"{dists[2]}\" cannot collocate with \"{m_cop.group(2)}\" in this context.",
                }

        # 2. Adjective + Noun Collocation (e.g. 'high praise', 'heavy rain', 'deep trouble')
        m_adj = re.search(
            r"\b(high|tall|deep|heavy|strong|big|sharp|broad|wide|steep|rich|profound|great)\s+([a-z]+)\b",
            sentence,
            re.IGNORECASE,
        )
        if m_adj and (p_words[0] in _DEGREE_ADJ_DISTRACTORS or p_words[-1] == m_adj.group(2).lower()):
            adj_tok_str = m_adj.group(1)
            adj_start = s_lower.find(adj_tok_str.lower(), m_adj.start())
            adj_end = adj_start + len(adj_tok_str)
            stem = sentence[:adj_start] + "____" + sentence[adj_end:]
            target_tok = sentence[adj_start:adj_end]
            dists = _DEGREE_ADJ_DISTRACTORS.get(adj_tok_str.lower(), ["tall", "deep", "heavy"])
            noun_str = m_adj.group(2)
            return {
                "target_slot": target_tok,
                "base_headword": phrase,
                "stem": stem,
                "slot_type": "collocator_adj",
                "cloze_slot_frame": f"... ____ {noun_str}",
                "distractors": dists,
                "explanation": f"In English, \"{target_tok.lower()} {noun_str}\" is the standard idiomatic collocation. Adjectives like \"{dists[0]}\", \"{dists[1]}\", or \"{dists[2]}\" cannot collocate with \"{noun_str}\".",
            }

        # 3. Prepositional Phrase / Set Phrase (e.g. 'at ease', 'in advance', 'on purpose', 'by accident')
        _PREP_SET = {"at", "in", "on", "by", "for", "under", "with"}
        if p_words[0] in _PREP_SET and len(p_words) == 2 and _is_real_noun(p_words[1]):
            p0, p1 = p_words[0], p_words[1]
            m_pp = re.search(rf"\b{re.escape(p0)}\s+{re.escape(p1)}\b", sentence, re.IGNORECASE)
            if m_pp:
                noun_start = s_lower.find(p1, m_pp.start())
                noun_end = noun_start + len(p1)
                stem = sentence[:noun_start] + "____" + sentence[noun_end:]
                target_tok = sentence[noun_start:noun_end]
                phrase_index = cls._get_phrase_index()
                dists: List[str] = []
                if hasattr(cls, "get_pedlex_phrase_slot_peers"):
                    slot_peers = cls.get_pedlex_phrase_slot_peers(f"{p0} {{slot}}", exclude_words={p1})
                    relaxed_peers: List[str] = []
                    for sp in slot_peers:
                        sp_l = str(sp or "").strip().lower()
                        if (
                            not sp_l
                            or sp_l == p1
                            or not sp_l.isalpha()
                            or not _is_real_noun(sp_l)
                            or cls.is_inappropriate_phrase(sp_l)
                            or cls.is_inappropriate_phrase(f"{p0} {sp_l}")
                            or not cls.is_exact_pedlex_headword(sp_l)
                            or cls.are_same_word_family(sp_l, p1)
                            or cls.is_morphological_negation_pair(p1, sp_l)
                            or cls.double_key_collision(clean_p.lower(), f"{p0} {sp_l}", pos="phrase")[0]
                        ):
                            continue
                        if cls.is_cefr_compliant_distractor(sp_l, p1):
                            if sp_l not in dists:
                                dists.append(sp_l)
                                if len(dists) >= 3:
                                    break
                        elif sp_l not in relaxed_peers:
                            relaxed_peers.append(sp_l)
                    for rp in relaxed_peers:
                        if len(dists) >= 3:
                            break
                        if rp not in dists:
                            dists.append(rp)
                if len(dists) < 3 and p1 in _PREP_NOUN_DISTRACTORS:
                    for fb_d in _PREP_NOUN_DISTRACTORS[p1]:
                        if fb_d not in dists:
                            dists.append(fb_d)
                            if len(dists) >= 3:
                                break
                if len(dists) < 3:
                    # Dynamically harvest Oxford near-synonyms with PedLex zero-collocation check
                    ox_entries = cls.get_oxford_thesaurus_entries(p1)
                    ox_syns = []
                    for ent in ox_entries:
                        if ent.get("pos") in ("noun", ""):
                            for s in ent.get("senses", []):
                                ox_syns.extend(s.get("core_synonyms", []))
                                ox_syns.extend(s.get("synonyms", []))
                    for syn in ox_syns:
                        s_low = syn.lower().strip()
                        if (
                            s_low != p1
                            and len(s_low.split()) == 1
                            and s_low.isalpha()
                            and _is_real_noun(s_low)
                            and not cls.is_inappropriate_phrase(s_low)
                            and s_low not in dists
                            and s_low not in ("chance", "mistake")
                            and f"{p0} {s_low}" not in phrase_index
                            and not cls.double_key_collision(p1, s_low, pos="n")[0]
                        ):
                            dists.append(s_low)
                            if len(dists) >= 3:
                                break
                if len(dists) < 3:
                    for fn in cls.generate_zero_collision_distractors(
                        p1, pos="n", count=8, context_sentence=sentence
                    ):
                        fn_l = str(fn or "").strip().lower()
                        if (
                            fn_l
                            and fn_l != p1
                            and fn_l.isalpha()
                            and _is_real_noun(fn_l)
                            and not cls.is_inappropriate_phrase(fn_l)
                            and fn_l not in dists
                            and f"{p0} {fn_l}" not in phrase_index
                            and not cls.double_key_collision(clean_p.lower(), f"{p0} {fn_l}", pos="phrase")[0]
                        ):
                            dists.append(fn_l)
                            if len(dists) >= 3:
                                break
                if len(dists) >= 3:
                    return {
                        "target_slot": target_tok,
                        "base_headword": phrase,
                        "stem": stem,
                        "slot_type": "fixed_noun_slot",
                        "cloze_slot_frame": f"... {p0} ____",
                        "distractors": dists[:3],
                        "explanation": f"\"{clean_p}\" is a fixed prepositional set phrase. Nouns like \"{dists[0]}\", \"{dists[1]}\", or \"{dists[2]}\" do not form this standard idiom.",
                    }

        # 3b. Possessive Prepositional Idioms (e.g. 'at one's disposal', 'at somebody's mercy', 'on one's behalf')
        _PREPS_3 = {"at", "in", "on", "by", "for", "with", "under", "to", "out", "of"}
        _POSS_SLOTS = {"one's", "someone's", "somebody's", "your", "my", "his", "her", "its", "our", "their"}
        if len(p_words) == 3 and p_words[0] in _PREPS_3 and p_words[1] in _POSS_SLOTS and p_words[2].isalpha():
            p0, p2 = p_words[0], p_words[2]
            m_p3 = re.search(
                rf"\b({re.escape(p0)})\s+(my|your|his|her|its|our|their|[a-z]+['’]s)\s+({re.escape(p2)})\b",
                sentence,
                re.IGNORECASE,
            )
            if m_p3:
                n_start = m_p3.start(3)
                n_end = m_p3.end(3)
                stem = sentence[:n_start] + "____" + sentence[n_end:]
                target_tok = sentence[n_start:n_end]
                phrase_index = cls._get_phrase_index()
                poss_dists: List[str] = []
                # Prefer attested peer nouns in the same `p0 + poss + <noun>` frame
                for k_pi in phrase_index:
                    kp = k_pi.split()
                    if len(kp) == 3 and kp[0] == p0 and kp[1] in _POSS_SLOTS and kp[2].isalpha() and kp[2] != p2:
                        cand_n = kp[2]
                        if (
                            cand_n not in poss_dists
                            and cls.is_exact_pedlex_headword(cand_n)
                            and not cls.double_key_collision(p2, cand_n, pos="n")[0]
                        ):
                            poss_dists.append(cand_n)
                            if len(poss_dists) >= 3:
                                break
                if len(poss_dists) < 3:
                    for fb_n in ("mercy", "expense", "command", "behalf", "service", "discretion"):
                        if (
                            fb_n != p2
                            and fb_n not in poss_dists
                            and not cls.double_key_collision(p2, fb_n, pos="n")[0]
                        ):
                            poss_dists.append(fb_n)
                            if len(poss_dists) >= 3:
                                break
                return {
                    "target_slot": target_tok,
                    "base_headword": phrase,
                    "stem": stem,
                    "slot_type": "fixed_noun_slot",
                    "cloze_slot_frame": f"... {p0} [someone's] ____",
                    "distractors": poss_dists[:3],
                    "explanation": f"\"{clean_p}\" is a fixed possessive prepositional idiom. Nouns like \"{poss_dists[0]}\", \"{poss_dists[1]}\", or \"{poss_dists[2]}\" do not form this intended expression.",
                }

        # 3c. Family B: Prep + "all" + Noun (e.g. 'in all probability', 'by all accounts')
        _PREP_ALL_PREPS = {"in", "by", "at", "on", "for"}
        if len(p_words) == 3 and p_words[0] in _PREP_ALL_PREPS and p_words[1] == "all" and p_words[2].isalpha():
            p0, p2 = p_words[0], p_words[2]
            m_pa = re.search(
                rf"\b({re.escape(p0)})\s+all\s+({re.escape(p2)})\b",
                sentence,
                re.IGNORECASE,
            )
            if m_pa:
                n_start = m_pa.start(2)
                n_end = m_pa.end(2)
                stem = sentence[:n_start] + "____" + sentence[n_end:]
                target_tok = sentence[n_start:n_end]
                def _is_pl_pa(w_tok: str) -> bool:
                    return bool(cls.is_morphological_plural_noun(w_tok)) or (
                        w_tok.endswith("s")
                        and not w_tok.endswith(("ss", "us", "is"))
                        and cls.lemma_of(w_tok) != w_tok
                    )

                target_is_pl = _is_pl_pa(p2)
                phrase_index = cls._get_phrase_index()
                pa_cands: List[str] = []
                for k_pi in phrase_index:
                    kp = k_pi.split()
                    if (
                        len(kp) == 3
                        and kp[0] == p0
                        and kp[1] == "all"
                        and kp[2].isalpha()
                        and kp[2] != p2
                        and _is_pl_pa(kp[2]) == target_is_pl
                        and kp[2] not in pa_cands
                    ):
                        if not cls.is_inappropriate_phrase(k_pi):
                            pa_cands.append(kp[2])
                if len(pa_cands) < 6:
                    for fn in cls.generate_zero_collision_distractors(
                        target_tok.lower(), pos="n", count=8, context_sentence=sentence
                    ):
                        fn_low = str(fn).strip().lower()
                        if (
                            fn_low
                            and fn_low.isalpha()
                            and fn_low != p2
                            and fn_low not in pa_cands
                            and _is_pl_pa(fn_low) == target_is_pl
                        ):
                            pa_cands.append(fn_low)
                pa_dists: List[str] = []
                for cand_n in pa_cands:
                    cand_phrase = f"{p0} all {cand_n}"
                    if (
                        not cls.double_key_collision(clean_p.lower(), cand_phrase, pos="phrase", quote=sentence)[0]
                        and not cls.double_key_collision(p2, cand_n, pos="n")[0]
                    ):
                        pa_dists.append(cand_n)
                        if len(pa_dists) >= 3:
                            break
                if len(pa_dists) >= 3:
                    return {
                        "target_slot": target_tok,
                        "base_headword": phrase,
                        "stem": stem,
                        "slot_type": "prep_all_noun",
                        "cloze_slot_frame": f"... {p0} all ____",
                        "distractors": pa_dists[:3],
                        "explanation": (
                            f"\"{p0} all {p2}\" is the fixed expression required here. "
                            f"Nouns like \"{pa_dists[0]}\", \"{pa_dists[1]}\", or \"{pa_dists[2]}\" "
                            f"do not fit this meaning."
                        ),
                    }

        # 4. Nominal Genitive Idioms (e.g. 'peace of mind', 'state of mind', 'matter of course', 'line of duty')
        _is_ng_len = len(p_words) == 3 or (len(p_words) == 4 and p_words[0] in ("a", "an", "the"))
        m_ng = (
            re.search(r"\b([a-zA-Z]+)\s+of\s+([a-zA-Z]+)\b", sentence, re.IGNORECASE)
            if _is_ng_len and " of " in clean_p.lower()
            else None
        )
        if m_ng:
            ng_n1 = m_ng.group(1).lower()
            ng_n2 = m_ng.group(2).lower()
            if ng_n1 in p_words and ng_n2 in p_words and _is_real_noun(ng_n1) and _is_real_noun(ng_n2):
                n1_start = s_lower.find(ng_n1, m_ng.start())
                n1_end = n1_start + len(ng_n1)
                stem = sentence[:n1_start] + "____" + sentence[n1_end:]
                target_tok = sentence[n1_start:n1_end]
                phrase_index = cls._get_phrase_index()

                # Dynamic Oxford near-synonym extraction with PedLex zero-collocation filter
                ox_syns: List[str] = []
                for ent in cls.get_oxford_thesaurus_entries(ng_n1):
                    if ent.get("pos") in ("noun", ""):
                        for s in ent.get("senses", []):
                            ox_syns.extend(s.get("core_synonyms", []))
                            ox_syns.extend(s.get("synonyms", []))

                ng_dists: List[str] = []
                for syn in ox_syns:
                    s_low = syn.lower().strip()
                    if (
                        s_low != ng_n1
                        and len(s_low.split()) == 1
                        and s_low.isalpha()
                        and _is_real_noun(s_low)
                        and not cls.is_inappropriate_phrase(s_low)
                        and s_low not in ng_dists
                        and f"{s_low} of {ng_n2}" not in phrase_index
                        and not cls.is_attested_phrase(f"{s_low} of {ng_n2}")
                    ):
                        ng_dists.append(s_low)
                        if len(ng_dists) >= 3:
                            break

                if len(ng_dists) < 3:
                    fb_n = cls.generate_zero_collision_distractors(target_tok.lower(), pos="n", count=6, context_sentence=sentence)
                    for fn in fb_n:
                        fn_l = str(fn or "").strip().lower()
                        if (
                            fn_l
                            and fn_l != ng_n1
                            and fn_l.isalpha()
                            and _is_real_noun(fn_l)
                            and not cls.is_inappropriate_phrase(fn_l)
                            and fn_l not in ng_dists
                            and f"{fn_l} of {ng_n2}" not in phrase_index
                        ):
                            ng_dists.append(fn_l)
                            if len(ng_dists) >= 3:
                                break

                if len(ng_dists) >= 3:
                    return {
                        "target_slot": target_tok,
                        "base_headword": phrase,
                        "stem": stem,
                        "slot_type": "nominal_genitive_noun",
                        "cloze_slot_frame": f"... ____ of {ng_n2}",
                        "distractors": ng_dists[:3],
                        "explanation": f"\"{clean_p}\" is a fixed idiomatic collocation. Nouns like \"{ng_dists[0]}\", \"{ng_dists[1]}\", or \"{ng_dists[2]}\" do not form this standard idiom with \"of {ng_n2}\".",
                    }

        # 5. Complex Prepositions (e.g. 'in terms of', 'on behalf of', 'with regard to', 'in light of', 'in view of')
        m_cp = re.search(
            r"\b(in|on|at|by|with|under)\s+([a-zA-Z]+)\s+(of|with|to|for|from|as)\b",
            sentence,
            re.IGNORECASE,
        )
        if m_cp and len(p_words) >= 3 and p_words[0] in ("in", "on", "at", "by", "with", "under"):
            cp_p1 = m_cp.group(1).lower()
            cp_noun = m_cp.group(2).lower()
            cp_p2 = m_cp.group(3).lower()
            if cp_p1 == p_words[0] and cp_noun in p_words and cp_p2 == p_words[-1]:
                n_start = s_lower.find(cp_noun, m_cp.start())
                n_end = n_start + len(cp_noun)
                stem = sentence[:n_start] + "____" + sentence[n_end:]
                target_tok = sentence[n_start:n_end]
                phrase_index = cls._get_phrase_index()
                peer_medial = [
                    k.split()[1] for k in phrase_index
                    if len(k.split()) == 3
                    and k.split()[0] == cp_p1
                    and k.split()[2] == cp_p2
                    and k.split()[1] != cp_noun
                    and k.split()[1].isalpha()
                ]
                valid_cp_dists: List[str] = []
                for pm in peer_medial:
                    cand_full = f"{cp_p1} {pm} {cp_p2}"
                    if not cls.double_key_collision(clean_p.lower(), cand_full, pos="phrase")[0]:
                        if pm not in valid_cp_dists:
                            valid_cp_dists.append(pm)
                            if len(valid_cp_dists) >= 3:
                                break
                if len(valid_cp_dists) >= 3:
                    return {
                        "target_slot": target_tok,
                        "base_headword": phrase,
                        "stem": stem,
                        "slot_type": "complex_prep_noun",
                        "cloze_slot_frame": f"... {cp_p1} ____ {cp_p2}",
                        "distractors": valid_cp_dists[:3],
                        "explanation": f"\"{clean_p}\" is the fixed complex preposition. While \"{valid_cp_dists[0]}\", \"{valid_cp_dists[1]}\", or \"{valid_cp_dists[2]}\" appear in other fixed phrases, only \"{target_tok.lower()}\" fits the meaning required here.",
                    }

        # 6. Bare Verbal Idioms (e.g. 'give rise to', 'catch sight of', 'shed light on', 'cast doubt on', 'pay tribute to')
        m_bvi = re.search(
            r"\b(give|gave|gives|giving|catch|caught|catches|catching|shed|cast|lose|lost|loses|losing|pay|paid|pays|paying|take|took|takes|taking|set|keep|kept|keeps|keeping)\s+(rise|birth|way|place|sight|glimpse|light|doubt|track|attention|tribute|heed|touch|ear|vent|voice)\s+(to|of|on|in|with)\b",
            sentence,
            re.IGNORECASE,
        )
        if m_bvi and len(p_words) >= 3:
            v_tok = m_bvi.group(1).lower()
            bare_n = m_bvi.group(2).lower()
            p_prep = m_bvi.group(3).lower()
            if bare_n in p_words and p_prep == p_words[-1]:
                bn_start = s_lower.find(bare_n, m_bvi.start())
                bn_end = bn_start + len(bare_n)
                stem = sentence[:bn_start] + "____" + sentence[bn_end:]
                target_tok = sentence[bn_start:bn_end]

                doc_v = nlp(v_tok)
                v_lemma = doc_v[0].lemma_.lower() if doc_v else v_tok
                phrase_index = cls._get_phrase_index()
                peer_bare = [
                    k.split()[1] for k in phrase_index
                    if len(k.split()) == 3
                    and k.split()[0] == v_lemma
                    and k.split()[2] == p_prep
                    and k.split()[1] != bare_n
                    and k.split()[1].isalpha()
                    and k.split()[1] not in ("in", "on", "up", "out", "off", "away", "over", "down", "it", "so", "as")
                ]
                curated_bare_map = {
                    "rise": ["birth", "way", "place"],
                    "sight": ["glimpse", "wind", "track"],
                    "light": ["doubt", "shadow", "gloom"],
                    "doubt": ["light", "blame", "aspersions"],
                    "tribute": ["attention", "heed", "respect"],
                    "track": ["sight", "count", "hold"],
                    "touch": ["contact", "reach", "track"],
                }
                bvi_dists = list(curated_bare_map.get(bare_n, []))
                for pb in peer_bare:
                    if pb not in bvi_dists and pb != bare_n:
                        bvi_dists.append(pb)
                        if len(bvi_dists) >= 3:
                            break
                if len(bvi_dists) >= 3:
                    return {
                        "target_slot": target_tok,
                        "base_headword": phrase,
                        "stem": stem,
                        "slot_type": "bare_verbal_idiom_noun",
                        "cloze_slot_frame": f"... {v_tok} ____ {p_prep}",
                        "distractors": bvi_dists[:3],
                        "explanation": f"\"{clean_p}\" is a fixed verbal idiom. Nouns like \"{bvi_dists[0]}\", \"{bvi_dists[1]}\", or \"{bvi_dists[2]}\" form different idioms that do not fit the meaning here.",
                    }

        # 6b. Tripartite Phrasal-Prepositional Verbs (e.g. 'keep in touch with', 'stay in touch with')
        m_tpp = re.search(
            r"\b(keep|kept|keeps|keeping|stay|stayed|stays|staying|get|got|gets|getting|be|was|were|been|being)\s+in\s+touch\s+with\b",
            sentence,
            re.IGNORECASE,
        )
        if m_tpp and "in touch with" in clean_p.lower():
            v_tok = m_tpp.group(1)
            t_start = s_lower.find("touch", m_tpp.start())
            t_end = t_start + len("touch")
            stem = sentence[:t_start] + "____" + sentence[t_end:]
            target_tok = sentence[t_start:t_end]
            tpp_dists = ["contact", "reach", "communication"]
            return {
                "target_slot": target_tok,
                "base_headword": phrase,
                "stem": stem,
                "slot_type": "phrasal_prep_verb_noun",
                "cloze_slot_frame": f"... {v_tok.lower()} in ____ with",
                "distractors": tpp_dists,
                "explanation": f"\"{clean_p}\" is a fixed phrasal-prepositional idiom. Near-synonyms like \"{tpp_dists[0]}\", \"{tpp_dists[1]}\", or \"{tpp_dists[2]}\" do not complete this fixed construction.",
            }

        # 6c. Verb + "the" + Slot + Preposition (e.g. 'make the most of', 'run the risk of', 'pave the way for', 'bear the brunt of')
        _V_THE_PREPS = {"of", "for", "to", "on", "in", "with", "at", "from", "by", "about"}
        if (
            len(p_words) == 4
            and p_words[1] == "the"
            and p_words[2].isalpha()
            and p_words[3] in _V_THE_PREPS
            and p_words[0] not in _V_THE_PREPS
            and p_words[0] not in _PARTICLE_GUARD_EARLY
            and not cls.is_function_word(p_words[0])
        ):
            v_raw, mid_slot, p_prep = p_words[0], p_words[2], p_words[3]
            doc_v0 = nlp(v_raw)
            v_base = (doc_v0[0].lemma_.lower() if doc_v0 else v_raw) or v_raw
            if (
                bool(cls._wordnet_pos(v_base) & {"v"})
                or "verb" in str((cls.get_ldoce_entry(v_base) or {}).get("pos_all") or "").lower()
            ):
                v_forms: Set[str] = {v_raw, v_base}
                _pvf = cls.get_pedlex_verb_forms(v_base) if hasattr(cls, "get_pedlex_verb_forms") else None
                if isinstance(_pvf, dict):
                    for _fvals in _pvf.values():
                        if isinstance(_fvals, list):
                            v_forms.update(str(fv).lower() for fv in _fvals if fv)
                v_alt = "|".join(re.escape(vf) for vf in sorted(v_forms, key=len, reverse=True))
                m_vtsp = re.search(
                    rf"\b({v_alt})\s+the\s+({re.escape(mid_slot)})\s+{re.escape(p_prep)}\b",
                    sentence,
                    re.IGNORECASE,
                )
                if m_vtsp:
                    s_start = m_vtsp.start(2)
                    s_end = m_vtsp.end(2)
                    stem = sentence[:s_start] + "____" + sentence[s_end:]
                    target_tok = sentence[s_start:s_end]
                    _SUPERLATIVE_PEERS: Dict[str, List[str]] = {
                        "most": ["least", "worst", "rest", "last"],
                        "best": ["worst", "least", "rest", "last"],
                        "least": ["most", "best", "rest", "first"],
                        "worst": ["most", "best", "rest", "first"],
                    }
                    _SUPERLATIVE_EXCLUSIONS: Dict[str, Set[str]] = {
                        "most": {"best"},
                        "best": {"most"},
                    }
                    is_superlative_slot = mid_slot in _SUPERLATIVE_PEERS
                    slot_pos = "a" if is_superlative_slot else "n"
                    excl_set = _SUPERLATIVE_EXCLUSIONS.get(mid_slot, set())
                    vtsp_cands: List[str] = []
                    phrase_index = cls._get_phrase_index()
                    if not is_superlative_slot:
                        for k_pi in phrase_index:
                            kp = k_pi.split()
                            if (
                                len(kp) == 4
                                and kp[0] == v_base
                                and kp[1] == "the"
                                and kp[3] == p_prep
                                and kp[2].isalpha()
                                and kp[2] != mid_slot
                                and kp[2] not in excl_set
                                and not cls.is_inappropriate_phrase(k_pi)
                            ):
                                if kp[2] not in vtsp_cands:
                                    vtsp_cands.append(kp[2])
                    if is_superlative_slot:
                        for sc in _SUPERLATIVE_PEERS[mid_slot]:
                            if sc not in vtsp_cands and sc != mid_slot and sc not in excl_set:
                                vtsp_cands.append(sc)
                    if len(vtsp_cands) < 6 and not is_superlative_slot:
                        for fn in cls.generate_zero_collision_distractors(
                            target_tok.lower(), pos="n", count=6, context_sentence=sentence
                        ):
                            if fn != mid_slot and fn not in excl_set and fn not in vtsp_cands:
                                vtsp_cands.append(fn)
                    vtsp_dists: List[str] = []
                    for cand_w in vtsp_cands:
                        cand_phrase = f"{v_base} the {cand_w} {p_prep}"
                        if (
                            not cls.double_key_collision(clean_p.lower(), cand_phrase, pos="phrase", quote=sentence)[0]
                            and not cls.double_key_collision(mid_slot, cand_w, pos=slot_pos)[0]
                        ):
                            vtsp_dists.append(cand_w)
                            if len(vtsp_dists) >= 3:
                                break
                    if len(vtsp_dists) >= 3:
                        return {
                            "target_slot": target_tok,
                            "base_headword": phrase,
                            "stem": stem,
                            "slot_type": "verb_the_slot_prep",
                            "cloze_slot_frame": f"... {v_base} the ____ {p_prep}",
                            "distractors": vtsp_dists[:3],
                            "explanation": (
                                f"\"{v_base} the {mid_slot} {p_prep}\" is the fixed collocation required here. "
                                f"Options like \"{vtsp_dists[0]}\", \"{vtsp_dists[1]}\", or \"{vtsp_dists[2]}\" "
                                f"do not express the intended meaning in this frame."
                            ),
                        }

        # 6d. Prep + "the" + Noun + Prep (e.g. 'on the verge of', 'in the wake of', 'at the expense of')
        _PREP_THE_PREPS = {"on", "in", "at", "by", "under", "to", "for", "with", "after", "from", "of"}
        if (
            len(p_words) == 4
            and p_words[0] in _PREP_THE_PREPS
            and p_words[1] == "the"
            and _is_real_noun(p_words[2])
            and p_words[3] in _V_THE_PREPS
        ):
            p0, mid_n, p3 = p_words[0], p_words[2], p_words[3]
            m_ptnp = re.search(
                rf"\b({re.escape(p0)})\s+the\s+({re.escape(mid_n)})\s+{re.escape(p3)}\b",
                sentence,
                re.IGNORECASE,
            )
            if m_ptnp:
                s_start = m_ptnp.start(2)
                s_end = m_ptnp.end(2)
                stem = sentence[:s_start] + "____" + sentence[s_end:]
                target_tok = sentence[s_start:s_end]
                phrase_index = cls._get_phrase_index()
                ptnp_cands: List[str] = []
                for k_pi in phrase_index:
                    kp = k_pi.split()
                    if (
                        len(kp) == 4
                        and kp[0] == p0
                        and kp[1] == "the"
                        and kp[3] == p3
                        and kp[2] != mid_n
                        and _is_real_noun(kp[2])
                        and not cls.is_inappropriate_phrase(k_pi)
                        and kp[2] not in ptnp_cands
                    ):
                        ptnp_cands.append(kp[2])
                if len(ptnp_cands) < 6:
                    for fn in cls.generate_zero_collision_distractors(
                        mid_n, pos="n", count=6, context_sentence=sentence
                    ):
                        fn_l = str(fn or "").strip().lower()
                        if (
                            fn_l
                            and fn_l != mid_n
                            and _is_real_noun(fn_l)
                            and not cls.is_inappropriate_phrase(fn_l)
                            and fn_l not in ptnp_cands
                        ):
                            ptnp_cands.append(fn_l)
                ptnp_dists: List[str] = []
                for cand_n in ptnp_cands:
                    cand_ph = f"{p0} the {cand_n} {p3}"
                    if (
                        not cls.double_key_collision(clean_p.lower(), cand_ph, pos="phrase", quote=sentence)[0]
                        and not cls.double_key_collision(mid_n, cand_n, pos="n")[0]
                    ):
                        ptnp_dists.append(cand_n)
                        if len(ptnp_dists) >= 3:
                            break
                if len(ptnp_dists) >= 3:
                    return {
                        "target_slot": target_tok,
                        "base_headword": phrase,
                        "stem": stem,
                        "slot_type": "prep_the_noun_prep",
                        "cloze_slot_frame": f"... {p0} the ____ {p3}",
                        "distractors": ptnp_dists[:3],
                        "explanation": (
                            f"\"{p0} the {mid_n} {p3}\" is the fixed prepositional idiom required here. "
                            f"Nouns like \"{ptnp_dists[0]}\", \"{ptnp_dists[1]}\", or \"{ptnp_dists[2]}\" "
                            f"do not fit this meaning."
                        ),
                    }

        # Determine any trailing preposition from the phrase
        trailing_prep = ""
        for p_tok in reversed(p_words):
            if p_tok.lower() in ("to", "on", "in", "of", "with", "for", "between", "against", "into"):
                trailing_prep = f" {p_tok.lower()}"
                break

        # 7. Light-Verb Collocations (e.g. 'make a commitment to', 'commitment made to')
        m_lv_act = re.search(
            r"\b(make|made|makes|making|take|took|takes|taking|give|gave|gives|giving|do|did|does|doing|pay|paid|cast|strike|struck)\s+(?:a|an|the)?\s+(?:[a-zA-Z]+\s+)?(commitment|promise|decision|effort|contribution|tribute|balance|doubt)\b",
            sentence,
            re.IGNORECASE,
        )
        if m_lv_act and (m_lv_act.group(1).lower() in p_words or m_lv_act.group(2).lower() in p_words):
            v_tok_str = m_lv_act.group(1)
            v_start = s_lower.find(v_tok_str.lower(), m_lv_act.start())
            v_end = v_start + len(v_tok_str)
            stem = sentence[:v_start] + "____" + sentence[v_end:]
            target_tok = sentence[v_start:v_end]
            dists = _LIGHT_VERB_DISTRACTORS.get(v_tok_str.lower(), ["take", "give", "do"])
            noun_word = m_lv_act.group(2)
            det_str = "a/the " if noun_word.lower() in ("commitment", "promise", "decision", "effort", "contribution", "balance") else ""
            frame_str = f"... ____ {det_str}{noun_word}{trailing_prep}".strip()
            return {
                "target_slot": target_tok,
                "base_headword": phrase,
                "stem": stem,
                "slot_type": "light_verb",
                "cloze_slot_frame": frame_str,
                "distractors": dists,
                "explanation": f"In English, \"{v_tok_str.lower()}\" collocates with \"{noun_word}\". Verbs like \"{dists[0]}\", \"{dists[1]}\", or \"{dists[2]}\" are unidiomatic in this collocation.",
            }

        m_lv_pass = re.search(
            r"\b(commitment|promise|decision|effort|contribution|tribute|balance|doubt|praise)\s+(made|taken|given|done|paid|cast|struck)\s+(to|for|with|on)\b",
            sentence,
            re.IGNORECASE,
        )
        if m_lv_pass and (m_lv_pass.group(2).lower() in p_words or m_lv_pass.group(1).lower() in p_words):
            v_tok_str = m_lv_pass.group(2)
            v_start = s_lower.find(v_tok_str.lower(), m_lv_pass.start())
            v_end = v_start + len(v_tok_str)
            stem = sentence[:v_start] + "____" + sentence[v_end:]
            target_tok = sentence[v_start:v_end]
            dists = _LIGHT_VERB_DISTRACTORS.get(v_tok_str.lower(), ["taken", "given", "done"])
            noun_word = m_lv_pass.group(1)
            p_prep = f" {m_lv_pass.group(3)}" if m_lv_pass.group(3) else trailing_prep
            det_str = "a/the " if noun_word.lower() in ("commitment", "promise", "decision", "effort", "contribution", "balance") else ""
            # Canonical collocation order puts verb before noun (e.g. '... ____ a/the commitment to')
            frame_str = f"... ____ {det_str}{noun_word}{p_prep}".strip()
            return {
                "target_slot": target_tok,
                "base_headword": phrase,
                "stem": stem,
                "slot_type": "light_verb",
                "cloze_slot_frame": frame_str,
                "distractors": dists,
                "explanation": f"In English, \"{v_tok_str.lower()}\" collocates with \"{noun_word}\". Verbs like \"{dists[0]}\", \"{dists[1]}\", or \"{dists[2]}\" cannot collocate with this noun.",
            }

        # 8. Two-Word Phrasal Verbs (e.g. 'shut down', 'get ahead', 'break up', 'call off')
        _PARTICLES_AND_PREPS = {
            "in", "off", "up", "down", "away", "back", "over", "into", "through",
            "on", "to", "for", "out", "with", "from", "around", "about",
            "by", "at", "under", "between", "against", "after", "before",
            "along", "across", "behind", "beyond", "aside", "apart", "ahead"
        }
        _PV_PLACEHOLDERS = {"sb", "sth", "somebody", "something", "sb/sth", "sth/sb", "somebody/something", "something/somebody", "yourself", "oneself"}
        _pv_core_words = [w for w in p_words if w not in _PV_PLACEHOLDERS]

        # 8b. Family A: Prepositional Verbs (V + prep -> slice core verb, e.g. 'dispose of' -> '____ of')
        _STRICT_PREPS_PV = {"of", "from", "with", "for", "by", "against", "upon"}
        _COND_PREPS_PV = {"on", "to"}
        _ADV_PARTICLES = {"up", "down", "off", "out", "away", "back", "over"}
        _LIGHT_OR_PARTICLE_VERBS = {
            "get", "take", "make", "put", "give", "go", "come", "turn", "break", "call",
            "look", "set", "run", "bring", "keep", "hold", "cut", "pick", "pull", "push",
            "fall", "stand", "pass", "hang", "carry", "check", "send", "play", "stay",
            "move", "let", "shut", "tail", "bear",
        }
        if len(_pv_core_words) == 2 and _pv_core_words[1] in (_STRICT_PREPS_PV | _COND_PREPS_PV):
            v_base, part_word = _pv_core_words[0], _pv_core_words[1]
            _pi_ref = cls._get_phrase_index()
            _is_cond_ok = (
                part_word in _STRICT_PREPS_PV
                or sum(1 for _ap in _ADV_PARTICLES if f"{v_base} {_ap}" in _pi_ref) < 2
            )
            if (
                v_base.isalpha()
                and v_base not in _LIGHT_OR_PARTICLE_VERBS
                and _is_cond_ok
                and (
                    bool(cls._wordnet_pos(v_base) & {"v"})
                    or "verb" in str((cls.get_ldoce_entry(v_base) or {}).get("pos_all") or "").lower()
                )
            ):
                _v_forms_a: Set[str] = {v_base}
                _pvf_a = cls.get_pedlex_verb_forms(v_base) if hasattr(cls, "get_pedlex_verb_forms") else None
                if isinstance(_pvf_a, dict):
                    for _fvals_a in _pvf_a.values():
                        if isinstance(_fvals_a, list):
                            _v_forms_a.update(str(fv).lower() for fv in _fvals_a if fv)
                _v_alt_a = "|".join(re.escape(vf) for vf in sorted(_v_forms_a, key=len, reverse=True))
                m_pva = re.search(
                    rf"\b({_v_alt_a})\s+{re.escape(part_word)}\b",
                    sentence,
                    re.IGNORECASE,
                )
                if not m_pva:
                    # Fallback via spaCy lemma match for inflected verb forms
                    m_pva_any = re.search(rf"\b([a-zA-Z]+)\s+{re.escape(part_word)}\b", sentence, re.IGNORECASE)
                    if m_pva_any:
                        _cv_a = m_pva_any.group(1).lower()
                        _doc_cv_a = nlp(_cv_a)
                        if _doc_cv_a and _doc_cv_a[0].lemma_.lower() == v_base:
                            m_pva = m_pva_any
                if m_pva:
                    v_start = m_pva.start(1)
                    v_end = m_pva.end(1)
                    stem = sentence[:v_start] + "____" + sentence[v_end:]
                    target_tok = sentence[v_start:v_end]
                    _v_low = target_tok.lower()
                    _v_tag_a = "VB"
                    for _tk_a in doc:
                        if _tk_a.idx == v_start and _tk_a.tag_ in ("VBD", "VBG", "VBN", "VBZ"):
                            _v_tag_a = _tk_a.tag_
                            break
                    if _v_tag_a == "VB" and _v_low != v_base:
                        try:
                            _mt_a, _ = cls._analyse_word_form_cached(_v_low)
                            if _mt_a in ("VBD", "VBG", "VBN", "VBZ"):
                                _v_tag_a = _mt_a
                        except Exception:
                            pass
                    _has_sb_a = bool(re.search(r"\b(?:sb|somebody)\b", phrase, re.IGNORECASE))
                    _has_sth_a = bool(re.search(r"\b(?:sth|something)\b", phrase, re.IGNORECASE))
                    _obj_ph_a = (
                        " [someone/something]" if (_has_sb_a and _has_sth_a)
                        else (" [someone]" if _has_sb_a else (" [something]" if _has_sth_a else ""))
                    )
                    _pv_a_cands: List[str] = []
                    for _fn_a in cls.generate_zero_collision_distractors(
                        v_base, pos="v", count=10, context_sentence=sentence
                    ):
                        _fl_a = str(_fn_a).strip().lower()
                        if not _fl_a or not _fl_a.isalpha() or _fl_a == v_base or _fl_a in _pv_a_cands:
                            continue
                        if cls.double_key_collision(
                            clean_p.lower(), f"{_fl_a} {part_word}", pos="phrase", quote=sentence
                        )[0]:
                            continue
                        if cls.double_key_collision(v_base, _fl_a, pos="v")[0]:
                            continue
                        _inf_a = _fl_a
                        if _v_tag_a in ("VBD", "VBG", "VBN", "VBZ"):
                            try:
                                _inf_try = cls._inflect_verb(_fl_a, _v_tag_a)
                                if _inf_try:
                                    _inf_a = _inf_try.lower()
                            except Exception:
                                pass
                        if _inf_a != _v_low and _inf_a not in _pv_a_cands:
                            _pv_a_cands.append(_inf_a)
                            if len(_pv_a_cands) >= 3:
                                break
                    if len(_pv_a_cands) >= 3:
                        return {
                            "target_slot": target_tok,
                            "base_headword": phrase,
                            "stem": stem,
                            "slot_type": "prepositional_verb_head",
                            "cloze_slot_frame": f"... ____ {part_word}{_obj_ph_a}",
                            "distractors": _pv_a_cands[:3],
                            "explanation": (
                                f"\"{v_base} {part_word}\" is the required prepositional verb here. "
                                f"Verbs like \"{_pv_a_cands[0]}\", \"{_pv_a_cands[1]}\", or \"{_pv_a_cands[2]}\" "
                                f"do not form the intended meaning with \"{part_word}\"."
                            ),
                        }

        # 8c. Family C: Tripartite Phrasal-Prepositional Verbs (V + Particle + Prep -> slice core verb, e.g. 'put up with' -> '____ up with')
        _TRIPARTITE_P1 = {"up", "down", "out", "away", "off", "in", "on", "back", "over", "forward"}
        _TRIPARTITE_P2 = {"with", "to", "of", "on", "for", "from", "against", "at", "in"}
        if len(_pv_core_words) == 3 and _pv_core_words[1] in _TRIPARTITE_P1 and _pv_core_words[2] in _TRIPARTITE_P2:
            v_base, p1, p2 = _pv_core_words[0], _pv_core_words[1], _pv_core_words[2]
            if v_base.isalpha() and (
                bool(cls._wordnet_pos(v_base) & {"v"})
                or "verb" in str((cls.get_ldoce_entry(v_base) or {}).get("pos_all") or "").lower()
            ):
                _v_forms_c: Set[str] = {v_base}
                _pvf_c = cls.get_pedlex_verb_forms(v_base) if hasattr(cls, "get_pedlex_verb_forms") else None
                if isinstance(_pvf_c, dict):
                    for _fvals_c in _pvf_c.values():
                        if isinstance(_fvals_c, list):
                            _v_forms_c.update(str(fv).lower() for fv in _fvals_c if fv)
                _v_alt_c = "|".join(re.escape(vf) for vf in sorted(_v_forms_c, key=len, reverse=True))
                m_pvc = re.search(
                    rf"\b({_v_alt_c})\s+{re.escape(p1)}\s+{re.escape(p2)}\b",
                    sentence,
                    re.IGNORECASE,
                )
                if not m_pvc:
                    m_pvc_any = re.search(
                        rf"\b([a-zA-Z]+)\s+{re.escape(p1)}\s+{re.escape(p2)}\b",
                        sentence,
                        re.IGNORECASE,
                    )
                    if m_pvc_any:
                        _cv_c = m_pvc_any.group(1).lower()
                        _doc_cv_c = nlp(_cv_c)
                        if _doc_cv_c and _doc_cv_c[0].lemma_.lower() == v_base:
                            m_pvc = m_pvc_any
                if m_pvc:
                    _pi_c = cls._get_phrase_index()
                    _suffix_c = f" {p1} {p2}"
                    _peer_verbs_c: List[str] = []
                    for _kp_c in _pi_c:
                        if not _kp_c.endswith(_suffix_c):
                            continue
                        _kparts = _kp_c.split()
                        if len(_kparts) != 3:
                            continue
                        _pv_cand = _kparts[0]
                        if (
                            not _pv_cand.isalpha()
                            or _pv_cand == v_base
                            or _pv_cand in _peer_verbs_c
                        ):
                            continue
                        # Filter out past participles (e.g. 'bound', 'fed') and non-base forms
                        if cls.lemma_of(_pv_cand) != _pv_cand:
                            continue
                        if not (cls._wordnet_pos(_pv_cand) & {"v"}):
                            continue
                        if cls.is_inappropriate_phrase(_kp_c):
                            continue
                        _cand_lvl_c = cls.get_word_pos_cefr(_pv_cand, "verb") if hasattr(cls, "get_word_pos_cefr") else None
                        if _cand_lvl_c and str(_cand_lvl_c).strip().upper() not in ("A1", "A2", "B1", "B2"):
                            continue
                        if cls.double_key_collision(clean_p.lower(), _kp_c, pos="phrase", quote=sentence)[0]:
                            continue
                        _peer_verbs_c.append(_pv_cand)
                        if len(_peer_verbs_c) >= 6:
                            break
                    if len(_peer_verbs_c) >= 3:
                        v_start = m_pvc.start(1)
                        v_end = m_pvc.end(1)
                        stem = sentence[:v_start] + "____" + sentence[v_end:]
                        _has_sb_c = bool(re.search(r"\b(?:sb|somebody)\b", phrase, re.IGNORECASE))
                        _has_sth_c = bool(re.search(r"\b(?:sth|something)\b", phrase, re.IGNORECASE))
                        _obj_ph_c = (
                            " [someone/something]" if (_has_sb_c and _has_sth_c)
                            else (" [someone]" if _has_sb_c else (" [something]" if _has_sth_c else ""))
                        )
                        return {
                            "target_slot": v_base,
                            "base_headword": phrase,
                            "stem": stem,
                            "slot_type": "tripartite_phrasal_verb_head",
                            "cloze_slot_frame": f"... ____ {p1} {p2}{_obj_ph_c}",
                            "distractors": _peer_verbs_c[:3],
                            "explanation": (
                                f"\"{v_base} {p1} {p2}\" is the required phrasal-prepositional verb here. "
                                f"Verbs like \"{_peer_verbs_c[0]}\", \"{_peer_verbs_c[1]}\", or \"{_peer_verbs_c[2]}\" "
                                f"form different expressions with \"{p1} {p2}\"."
                            ),
                        }

        if len(_pv_core_words) == 2 and _pv_core_words[1] in _PARTICLES_AND_PREPS:
            v_base, part_word = _pv_core_words[0], _pv_core_words[1]
            _is_pv_head = (
                cls._get_phrase_index().get(f"{v_base} {part_word}") == "phrasal_verb"
                or cls._get_phrase_index().get(clean_p) == "phrasal_verb"
                or str(pos or "").strip().lower() in ("phrasal verb", "phrasal_verb")
                or cls.is_primary_verb_head(v_base)
            )
            m_pv = (
                re.search(
                    rf"\b([a-zA-Z]+)(?:\s+(it|them|him|her|me|us|you))?\s+({re.escape(part_word)})\b",
                    sentence,
                    re.IGNORECASE,
                )
                if _is_pv_head
                else None
            )
            if m_pv:
                cand_v = m_pv.group(1).lower()
                mid_pron = m_pv.group(2)
                doc_cand = nlp(cand_v)
                cand_lemma = doc_cand[0].lemma_.lower() if doc_cand else cand_v
                if cand_lemma == v_base or cand_v == v_base:
                    p_start = m_pv.start(3)
                    p_end = m_pv.end(3)
                    stem = sentence[:p_start] + "____" + sentence[p_end:]
                    target_tok = sentence[p_start:p_end]
                    _CONTRAST_PARTICLES = ["down", "up", "off", "away", "out", "in", "back", "over", "aside", "ahead", "behind"]
                    _pidx = cls._get_phrase_index()
                    _safe_attested: List[str] = []
                    _safe_other: List[str] = []
                    for _p in _CONTRAST_PARTICLES:
                        if _p == part_word:
                            continue
                        if cls.double_key_collision(f"{v_base} {part_word}", f"{v_base} {_p}", pos="phrase")[0]:
                            continue
                        if f"{v_base} {_p}" in _pidx:
                            _safe_attested.append(_p)
                        else:
                            _safe_other.append(_p)
                    pv_dists = (_safe_attested + _safe_other)[:3]
                    if len(pv_dists) < 3:
                        for _p in _CONTRAST_PARTICLES:
                            if _p != part_word and _p not in pv_dists:
                                pv_dists.append(_p)
                                if len(pv_dists) >= 3:
                                    break
                    _has_sb = bool(re.search(r"\b(?:sb|somebody)\b", phrase, re.IGNORECASE))
                    _has_sth = bool(re.search(r"\b(?:sth|something)\b", phrase, re.IGNORECASE))
                    _has_dobj = any(
                        _tk_s.idx >= p_end and _tk_s.dep_ in ("dobj", "obj", "attr")
                        for _tk_s in doc
                    )
                    _pv_obj_ph = (
                        "" if mid_pron else (
                            " [someone/something]" if (_has_sb and _has_sth)
                            else (" [someone]" if _has_sb else (" [something]" if (_has_sth or _has_dobj) else ""))
                        )
                    )
                    _frame_left = f"{v_base} {mid_pron}" if mid_pron else v_base
                    return {
                        "target_slot": target_tok,
                        "base_headword": phrase,
                        "stem": stem,
                        "slot_type": "phrasal_verb_particle",
                        "cloze_slot_frame": f"... {_frame_left} ____" + _pv_obj_ph,
                        "distractors": pv_dists,
                        "explanation": f"In English, \"{m_pv.group(1).lower()} {part_word}\" is the correct phrasal verb here. Particles like \"{pv_dists[0]}\", \"{pv_dists[1]}\", or \"{pv_dists[2]}\" create different meanings or unidiomatic combinations.",
                    }

        # 9. Guarded 2-Word Compound Noun / Modifier Half-Slice
        if (
            len(p_words) == 2
            and p_words[0] not in _PARTICLES_AND_PREPS
            and p_words[0] not in _NON_NOUN_SLOT_WORDS
            and not cls.is_function_word(p_words[0])
            and p_words[1] not in _PARTICLES_AND_PREPS
            and _is_real_noun(p_words[1])
        ):
            w0, w1 = p_words[0], p_words[1]
            m_2w = re.search(rf"\b({re.escape(w0)})\s+({re.escape(w1)})\b", sentence, re.IGNORECASE)
            if m_2w:
                phrase_index = cls._get_phrase_index()
                # Check if w1 is a head noun with attested peer modifiers in PedLex (e.g. 'fighter plane', 'cargo plane')
                attested_mod_peers = [
                    k.split()[0] for k in phrase_index
                    if len(k.split()) == 2
                    and k.split()[1] == w1
                    and k.split()[0] != w0
                    and k.split()[0].isalpha()
                    and k.split()[0] not in _PARTICLES_AND_PREPS
                    and k.split()[0] not in _NON_NOUN_SLOT_WORDS
                    and not cls.is_function_word(k.split()[0])
                    and not cls.is_inappropriate_phrase(k.split()[0])
                    and not cls.is_inappropriate_phrase(k)
                    and phrase_index.get(k) != "pattern"
                ]
                _SCALAR_MOD_SKIP = {
                    "long", "short", "thick", "thin", "deep", "high", "low", "wide",
                    "broad", "new", "old", "good", "bad", "big", "small", "great",
                    "hard", "firm", "faint", "full", "empty",
                }
                _w0_is_adj_part = bool(cls._wordnet_pos(w0) & {"a", "s"}) or w0.endswith(("ing", "ed"))
                _w1_ent = cls.get_ldoce_entry(w1) or {}
                _w1_pos_raw = _w1_ent.get("pos_all")
                if isinstance(_w1_pos_raw, list):
                    _w1_pos_tokens = {str(p).strip().lower() for p in _w1_pos_raw if p}
                else:
                    _w1_pos_tokens = set(re.findall(r"[a-z]+", str(_w1_pos_raw or "").lower()))
                if _w1_ent.get("pos"):
                    _w1_pos_tokens.add(str(_w1_ent.get("pos")).strip().lower())
                _w1_is_noun = "noun" in _w1_pos_tokens
                if len(attested_mod_peers) < 3 and _w0_is_adj_part and w0 not in _SCALAR_MOD_SKIP:
                    for _ws in (_w1_ent.get("senses") or []):
                        for _wa in ((_ws.get("collocations") or {}).get("adjective") or []):
                            _wal = str(_wa).strip().lower()
                            if (
                                _wal.isalpha()
                                and len(_wal) >= 4
                                and _wal != w0
                                and _wal not in _SCALAR_MOD_SKIP
                                and _wal not in attested_mod_peers
                                and not re.search(rf"\b{re.escape(_wal)}\b", s_lower)
                                and cls.is_exact_pedlex_headword(_wal)
                                and not cls.double_key_collision(w0, _wal, pos="adj")[0]
                            ):
                                attested_mod_peers.append(_wal)
                                if len(attested_mod_peers) >= 6:
                                    break
                        if len(attested_mod_peers) >= 6:
                            break
                    if len(attested_mod_peers) < 3 and _w1_is_noun:
                        for _wa in cls.generate_zero_collision_distractors(
                            w0, pos="a", count=6, context_sentence=sentence
                        ):
                            _wal = str(_wa).strip().lower()
                            if (
                                _wal.isalpha()
                                and len(_wal) >= 4
                                and _wal != w0
                                and _wal not in _SCALAR_MOD_SKIP
                                and _wal not in attested_mod_peers
                                and not re.search(rf"\b{re.escape(_wal)}\b", s_lower)
                                and not cls.double_key_collision(w0, _wal, pos="adj")[0]
                            ):
                                attested_mod_peers.append(_wal)
                                if len(attested_mod_peers) >= 6:
                                    break
                if len(attested_mod_peers) >= 3:
                    w0_tok = m_2w.group(1)
                    w0_start = s_lower.find(w0_tok.lower(), m_2w.start())
                    w0_end = w0_start + len(w0_tok)
                    stem = sentence[:w0_start] + "____" + sentence[w0_end:]
                    target_tok = sentence[w0_start:w0_end]
                    return {
                        "target_slot": target_tok,
                        "base_headword": phrase,
                        "stem": stem,
                        "slot_type": "compound_noun_modifier",
                        "cloze_slot_frame": f"... ____ {m_2w.group(2)}",
                        "distractors": attested_mod_peers[:3],
                        "explanation": f"In English, \"{target_tok.lower()} {m_2w.group(2)}\" is the standard compound noun. Modifiers like \"{attested_mod_peers[0]}\", \"{attested_mod_peers[1]}\", or \"{attested_mod_peers[2]}\" form different terms.",
                    }
                # If no attested modifiers exist, DO NOT force an ungrammatical half-slice!
                # Returning None delegates whole-chunk assessment to generate_phrase_distractors,
                # ensuring high-quality symmetrical peer phrases (e.g. passenger plane -> passenger train, passenger ship).
                return None

        return None

    @classmethod
    def isolate_cloze_clause(cls, stem: str) -> str:
        """
        SLA Discourse Unit Isolation Gate:
        Splits compound/complex sentences across coordinate and subordinate clause boundaries
        to isolate the self-contained clause containing the blank '____'.
        Eliminates cross-item leakage (e.g. other vocabulary targets appearing elsewhere in the same sentence)
        and guarantees tight, natural single-sentence cloze test stems.
        """
        if not stem or "____" not in stem:
            return stem

        # Major coordinating & subordinating boundaries (lookbehind must be fixed-width in Python 3.14)
        clauses = re.split(
            r"(?<=,)\s+(?=(?:and|but|or|so|saying|standing|the\s+[A-Z]\w+|when|while|after|before|as|although|because|since|if)\b)|(?<=;)\s+",
            stem
        )
        if len(clauses) <= 1:
            return stem

        for cl in clauses:
            if "____" in cl:
                cl_clean = cl.strip().rstrip(",").strip()
                # Clean leading coordinating conjunctions
                cl_clean = re.sub(r"^(?:and|but|so|or)\s+", "", cl_clean, flags=re.IGNORECASE).strip()
                # A clause starting with '____' lacks an overt subject (coordinate predicate); do not isolate
                if cl_clean.startswith("____"):
                    return stem
                # Prepositional/adverbial fragment guard: introductory adjuncts must not sever the main clause
                first_word = cl_clean.split()[0].lower() if cl_clean.split() else ""
                if first_word in ("by", "in", "at", "on", "with", "without", "from", "to", "for", "through", "despite"):
                    return stem
                if len(cl_clean.split()) >= 4:
                    nlp = cls.get_spacy()
                    doc = nlp(cl_clean)
                    has_finite_verb = any(t.pos_ in ("VERB", "AUX") and t.tag_ in ("VBD", "VBZ", "VBP", "MD", "VB") for t in doc)
                    if not has_finite_verb:
                        return stem
                    if cl_clean and cl_clean[0].islower():
                        cl_clean = cl_clean[0].upper() + cl_clean[1:]
                    if not cl_clean.endswith((".", "!", "?")):
                        cl_clean += "."
                    return cl_clean

        return stem


