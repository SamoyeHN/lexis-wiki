"""
Three-stage OALD 10 example pre-selection pipeline extracted from QuizPatternsMixin.

Stages execute sequentially over `_ExampleSelectState`:
  1. `_gather_oald_example_candidates`: Gate 2 sense-isolation, `-ed` adj pool, OALD 10 candidates
  2. `_score_oald_example_candidates`: hygiene filters, syntax/collocation/length scoring rubric
  3. `_select_and_sync_winning_example`: quality floor & `best_pattern` synchronization
"""

from dataclasses import dataclass
import re
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class _ExampleSelectState:
    """Explicit state carried across the 3-stage example selection pipeline."""

    final_target: str
    base_word: str
    canonical_pos: str
    target_entry: Optional[Dict[str, Any]]
    locked_sense: Optional[Dict[str, Any]]
    t_s_idx: Optional[int]
    definition: Optional[str] = None
    quote: Optional[str] = None
    anchor: Optional[str] = None
    anchor_type: Optional[str] = None
    best_pattern: Optional[str] = None
    current_example: Optional[str] = None
    is_attributive_only_adj: bool = False
    is_copula_adj: bool = False
    is_plural_noun: bool = False
    has_uncountable_contrast_foil: bool = False

    # Cross-stage pipeline state
    _complete_map: Any = None
    _ex_colloc_word: Any = None
    _gramexa_order_map: Any = None
    _has_curated_sense_sent: Any = None
    _sense_ex_pat_kws: Any = None
    bw_low: Any = None
    clean_current: Any = None
    ft_low: Any = None
    is_poly: Any = None
    q_alnum: Any = None
    q_norm: Any = None
    raw_candidates: Any = None
    s_kws: Any = None
    scored_exs: Any = None
    t_forms: Any = None


class QuizExampleSelectorMixin:
    @classmethod
    def select_optimal_example(
        cls,
        final_target: str,
        base_word: str,
        canonical_pos: str,
        target_entry: Optional[Dict[str, Any]],
        locked_sense: Optional[Dict[str, Any]],
        t_s_idx: Optional[int],
        definition: Optional[str] = None,
        quote: Optional[str] = None,
        anchor: Optional[str] = None,
        anchor_type: Optional[str] = None,
        best_pattern: Optional[str] = None,
        current_example: Optional[str] = None,
        is_attributive_only_adj: bool = False,
        is_copula_adj: bool = False,
        is_plural_noun: bool = False,
        has_uncountable_contrast_foil: bool = False,
    ) -> Tuple[Optional[str], Optional[str], str]:
        """
        Optimal Example Pre-Selector (pure OALD 10 track).
        Evaluates sense-isolated candidate examples from `pedlex.db`:
          1. Locked `Sense.pattern_bundles` (`gramexa`) & `Sense.examples`
          2. `current_example` / OALD extra-examples (when sense-isolated)
          3. Monosemous-only cross-entry OALD 10 `search_corpus_examples` fallback
        Returns `(winning_example, synchronized_pattern, winning_source_tier)`.
        """
        st = _ExampleSelectState(
            final_target=final_target,
            base_word=base_word,
            canonical_pos=canonical_pos,
            target_entry=target_entry,
            locked_sense=locked_sense,
            t_s_idx=t_s_idx,
            definition=definition,
            quote=quote,
            anchor=anchor,
            anchor_type=anchor_type,
            best_pattern=best_pattern,
            current_example=current_example,
            is_attributive_only_adj=is_attributive_only_adj,
            is_copula_adj=is_copula_adj,
            is_plural_noun=is_plural_noun,
            has_uncountable_contrast_foil=has_uncountable_contrast_foil,
        )
        early = cls._gather_oald_example_candidates(st)
        if early is not None:
            return early
        cls._score_oald_example_candidates(st)
        return cls._select_and_sync_winning_example(st)

    @classmethod
    def _gather_oald_example_candidates(cls, st: _ExampleSelectState) -> Optional[Tuple[Optional[str], Optional[str], str]]:
        base_word = st.base_word
        best_pattern = st.best_pattern
        canonical_pos = st.canonical_pos
        current_example = st.current_example
        definition = st.definition
        final_target = st.final_target
        locked_sense = st.locked_sense
        quote = st.quote
        t_s_idx = st.t_s_idx
        target_entry = st.target_entry

        ft_low = (final_target or "").strip().lower()
        bw_low = (base_word or ft_low).strip().lower()
        q_norm = re.sub(r"\s+", " ", (quote or "").strip()).lower()
        q_alnum = re.sub(r"[^a-z0-9 ]", "", q_norm).strip()
        senses_all = (target_entry or {}).get("senses") or []
        is_poly = len(senses_all) > 1 and locked_sense is not None
        clean_current = current_example if (current_example and not cls._is_dirty_example(current_example)) else None

        # Supplemental OALD 10 `-ed` adjective pool when LDOCE lacks a standalone adjective entry (e.g. `impressed`)
        oald_ed_candidates: List[Tuple[str, Optional[str], str]] = []
        if canonical_pos == "adj" and (ft_low.endswith("ed") or bw_low.endswith("ed")):
            _has_ldoce_adj_sense = False
            if target_entry:
                _te_word = str(target_entry.get("word") or "").strip().lower()
                if _te_word in (ft_low, bw_low) and _te_word.endswith("ed"):
                    _t_epos = str(target_entry.get("pos") or "").lower()
                    if "adjective" in _t_epos:
                        _has_ldoce_adj_sense = True
                    else:
                        for _s in (target_entry.get("senses") or []):
                            if isinstance(_s, dict) and str(_s.get("pos") or _t_epos).lower().startswith("adj"):
                                _has_ldoce_adj_sense = True
                                break
            if not _has_ldoce_adj_sense:
                oald_ed = cls.get_oald_ed_adj_entry(ft_low) or cls.get_oald_ed_adj_entry(bw_low)
                if oald_ed:
                    for _oex in (oald_ed.get("examples") or []):
                        if _oex:
                            oald_ed_candidates.append((str(_oex), None, "oald_ed_adj"))

        # Gate 2 Sense-Isolation Invariant (宁缺勿滥): a polysemous single-word target whose sense could not be
        # locked must never harvest examples from any compartment, because no sense isolation is possible.
        # Only the upstream-verified `current_example` (or standalone OALD 10 `-ed` adjective pool) may pass through.
        if len(senses_all) > 1 and locked_sense is None and " " not in ft_low and not oald_ed_candidates:
            return clean_current, best_pattern, "none"
        if oald_ed_candidates:
            # Avoid harvesting active-verb examples from a mismatched LDOCE verb entry (e.g. `impress`)
            current_example = None
            target_entry = None
            locked_sense = None
            t_s_idx = None
            is_poly = False

        # Precompute sense-isolation keyword sets (`locked_def_kws` vs `other_sense_kws`)
        s_kws: Set[str] = set()
        o_kws: Set[str] = set()
        if locked_sense is not None:
            l_blob = " ".join([
                str(locked_sense.get("signpost") or ""),
                str(definition or locked_sense.get("definition") or ""),
                "" if is_poly else " ".join(str(x) for x in (locked_sense.get("examples") or [])),
                " ".join(str(x) for x in (locked_sense.get("synonyms") or [])),
                " ".join(str(x) for x in (locked_sense.get("patterns") or [])),
            ]).lower()
            _def_meta_stopwords = {
                "member", "members", "group", "groups", "organization", "organizations",
                "system", "systems", "part", "parts", "number", "amount", "kind", "type", "form"
            }
            s_kws = {
                w for w in re.findall(r"[a-z]{4,}", l_blob)
                if w not in (ft_low, bw_low) and w not in cls._ANCHOR_STOPWORDS and w not in _def_meta_stopwords
            }
            if is_poly:
                for idx_o, s_o in enumerate(senses_all):
                    if s_o is locked_sense or (t_s_idx is not None and idx_o == t_s_idx):
                        continue
                    o_blob = " ".join([
                        str(s_o.get("signpost") or ""),
                        str(s_o.get("definition") or ""),
                        " ".join(str(x) for x in (s_o.get("examples") or [])[:4]),
                        " ".join(str(x) for x in (s_o.get("synonyms") or [])),
                    ]).lower()
                    o_kws |= {
                        w for w in re.findall(r"[a-z]{4,}", o_blob)
                        if w not in (ft_low, bw_low) and w not in cls._ANCHOR_STOPWORDS
                    }
                disc_s_kws = s_kws - o_kws
                if disc_s_kws:
                    s_kws = disc_s_kws
                o_kws -= s_kws

        def _passes_sense_isolation(probe_text: str, explicit_indices: Optional[List[int]] = None, strict_positive: bool = False) -> bool:
            if not is_poly:
                return True
            if isinstance(explicit_indices, list) and explicit_indices and t_s_idx is not None:
                return t_s_idx in explicit_indices
            words = {
                w for w in re.findall(r"[a-z]{4,}", (probe_text or "").lower())
                if w not in (ft_low, bw_low) and w not in cls._ANCHOR_STOPWORDS
            }
            pos_cnt = len(words & s_kws)
            neg_cnt = len(words & o_kws)
            if neg_cnt > pos_cnt:
                return False
            if strict_positive and s_kws and pos_cnt == 0:
                return False
            return True

        # Gather `(example_text, pattern_hint, source_tier)` candidates
        raw_candidates: List[Tuple[str, Optional[str], str]] = []

        # Source: Locked OALD 10 `Sense.pattern_bundles` & `Sense.examples`
        _gramexa_order_map: Dict[str, int] = {}
        if locked_sense:
            _sense_pbs = list(cls.extract_sense_pattern_bundles(locked_sense, final_target, quote=quote or ""))
            for pb_idx, pb in enumerate(_sense_pbs):
                if pb.get("example") and (pb.get("source") or "native") == "gramexa":
                    pb_ex_str = str(pb["example"])
                    raw_candidates.append((pb_ex_str, pb.get("pattern"), "pattern_bundle_gramexa"))
                    _pb_ex_norm = re.sub(r"\s+", " ", pb_ex_str).strip().lower()
                    if _pb_ex_norm and _pb_ex_norm not in _gramexa_order_map:
                        _gramexa_order_map[_pb_ex_norm] = pb_idx
            for s_ex in (locked_sense.get("examples") or []):
                s_ex_txt = s_ex.get("text") if isinstance(s_ex, dict) else str(s_ex or "")
                if s_ex_txt:
                    raw_candidates.append((s_ex_txt, best_pattern, "sense_example"))
            for pb in _sense_pbs:
                if pb.get("example") and (pb.get("source") or "native") != "gramexa":
                    src_tag = f"pattern_bundle_{pb.get('source') or 'native'}"
                    raw_candidates.append((str(pb["example"]), pb.get("pattern"), src_tag))

        if current_example and (" " in ft_low or not is_poly or _passes_sense_isolation(current_example)):
            raw_candidates.append((current_example, best_pattern, "sense_example" if " " in ft_low else "collocation_anchor"))
        raw_candidates.extend(oald_ed_candidates)
        corpus_candidates: List[Tuple[str, Optional[str], str]] = []
        _sense_ex_pat_parts: List[str] = [
            " ".join(str(x) for x in ((locked_sense or {}).get("examples") or [])),
            " ".join(str(x) for x in ((locked_sense or {}).get("patterns") or [])),
        ]
        if locked_sense:
            for _spb in cls.extract_sense_pattern_bundles(locked_sense, final_target, quote=quote or ""):
                if _spb.get("example"):
                    _sense_ex_pat_parts.append(str(_spb["example"]))
                if _spb.get("pattern"):
                    _sense_ex_pat_parts.append(str(_spb["pattern"]))
        _sense_ex_pat_blob = " ".join(_sense_ex_pat_parts).lower()
        _sense_ex_pat_kws: Set[str] = set()
        for _sw in re.findall(r"[a-z]{4,}", _sense_ex_pat_blob):
            if _sw not in (ft_low, bw_low) and _sw not in cls._ANCHOR_STOPWORDS:
                _sense_ex_pat_kws.add(_sw)
                _sense_ex_pat_kws.add(cls.lemma_of(_sw))
        _ex_colloc_word: Dict[str, str] = {}
        if target_entry:
            for c_list in ((target_entry.get("collocations") or {}).values()):
                for c_it in (c_list or []):
                    if not isinstance(c_it, dict) or not c_it.get("example"):
                        continue
                    if c_it.get("pos") and canonical_pos in ("noun", "verb", "adj", "adv") and cls._pos_code(c_it["pos"]) != cls._pos_code(canonical_pos):
                        continue
                    if canonical_pos == "verb" and c_it.get("syntax_role") in ("ed_adj", "ing_adj", "other_pos"):
                        continue
                    c_src = str(c_it.get("source") or "entry").strip().lower()
                    if c_src == "corpus":
                        continue
                    c_colloc_str = str(c_it.get("collocation") or "").strip()
                    c_colloc_kws = {
                        w for w in re.findall(r"[a-z]{4,}", c_colloc_str.lower())
                        if w not in (ft_low, bw_low) and w not in cls._ANCHOR_STOPWORDS
                    }
                    _colloc_attested_in_sense = bool(
                        c_src != "corpus"
                        and c_colloc_kws
                        and (c_colloc_kws & _sense_ex_pat_kws)
                        and not (c_colloc_kws & o_kws)
                    )
                    c_probe = f"{c_colloc_str} {c_it.get('gloss') or ''} {c_it.get('example') or ''}"
                    if _colloc_attested_in_sense or _passes_sense_isolation(c_probe, c_it.get("sense_indices"), strict_positive=True):
                        if is_poly and s_kws and not _colloc_attested_in_sense:
                            c_w = {w for w in re.findall(r"[a-z]{4,}", c_probe.lower()) if w not in (ft_low, bw_low) and w not in cls._ANCHOR_STOPWORDS}
                            if not (c_w & s_kws) and not c_it.get("sense_indices"):
                                continue
                        c_pat_hint = (
                            c_colloc_str
                            if (
                                c_colloc_str
                                and " " in c_colloc_str
                                and c_src != "corpus"
                                and (cls.text_contains_form(c_colloc_str, bw_low) or cls.text_contains_form(c_colloc_str, ft_low))
                            )
                            else None
                        )
                        _c_ex_norm = re.sub(r"\s+", " ", str(c_it["example"])).strip().lower()
                        _c_primary = next(
                            (
                                w for w in re.findall(r"[a-z]{3,}", c_colloc_str.lower())
                                if w not in (ft_low, bw_low) and w not in cls._ANCHOR_STOPWORDS
                            ),
                            "",
                        )
                        if _c_primary and _c_ex_norm not in _ex_colloc_word:
                            _ex_colloc_word[_c_ex_norm] = _c_primary
                        if c_src == "corpus":
                            corpus_candidates.append((str(c_it["example"]), None, "collocations_corpus"))
                        else:
                            raw_candidates.append((str(c_it["example"]), c_pat_hint, "collocations_entry"))
            for cc_it in (target_entry.get("cross_collocations") or []):
                if not isinstance(cc_it, dict):
                    continue
                if cc_it.get("pos") and canonical_pos in ("noun", "verb", "adj", "adv") and cls._pos_code(cc_it["pos"]) != cls._pos_code(canonical_pos):
                    continue
                cc_exs = ([cc_it["example"]] if cc_it.get("example") else []) + (cc_it.get("examples") or [])
                for cc_ex in cc_exs:
                    if not cc_ex:
                        continue
                    cc_probe = f"{cc_it.get('collocation') or ''} {cc_it.get('gloss') or ''} {cc_ex}"
                    if _passes_sense_isolation(cc_probe, cc_it.get("sense_indices"), strict_positive=True):
                        cc_colloc_str = str(cc_it.get("collocation") or "").strip()
                        cc_pat_hint = (
                            cc_colloc_str
                            if (
                                cc_colloc_str
                                and " " in cc_colloc_str
                                and (cls.text_contains_form(cc_colloc_str, bw_low) or cls.text_contains_form(cc_colloc_str, ft_low))
                            )
                            else None
                        )
                        _cc_ex_norm = re.sub(r"\s+", " ", str(cc_ex)).strip().lower()
                        _cc_primary = next(
                            (
                                w for w in re.findall(r"[a-z]{3,}", cc_colloc_str.lower())
                                if w not in (ft_low, bw_low) and w not in cls._ANCHOR_STOPWORDS
                            ),
                            "",
                        )
                        if _cc_primary and _cc_ex_norm not in _ex_colloc_word:
                            _ex_colloc_word[_cc_ex_norm] = _cc_primary
                        raw_candidates.append((str(cc_ex), cc_pat_hint, "cross_collocations"))

        # Only fall back to unedited BNC corpus collocation dumps if no curated dictionary compartment
        # provides a complete finite sentence (or author-curated sense sentence) containing the target word/noun form.
        _has_curated_sense_sent = any(
            (
                t_tier in ("sense_example", "grammar_boxes")
                or str(t_tier).startswith("pattern_bundle_")
            )
            and len(re.findall(r"[A-Za-z]+", str(r_ex or ""))) >= 5
            and str(r_ex or "").strip()[-1:] in ".?!"
            and (
                re.search(rf"\b{re.escape(ft_low)}\b", str(r_ex or "").lower())
                if canonical_pos == "adv"
                else (cls.text_contains_form(r_ex, ft_low) or cls.text_contains_form(r_ex, bw_low))
            )
            for r_ex, _, t_tier in raw_candidates
        )
        if corpus_candidates and not _has_curated_sense_sent and not any(
            cls._is_complete_finite_sentence(r_ex)
            and (
                re.search(rf"\b{re.escape(ft_low)}\b", str(r_ex or "").lower())
                if canonical_pos == "adv"
                else (cls.text_contains_form(r_ex, ft_low) or cls.text_contains_form(r_ex, bw_low))
            )
            for r_ex, _, _ in raw_candidates
        ):
            raw_candidates.extend(corpus_candidates)

        # For derived or sparse monosemous entries (e.g. `-ly` adverbs or `thereafter`), harvest
        # authentic OALD 10 cross-entry examples via `search_corpus_examples` when no locked-sense
        # example provides a complete finite sentence containing `ft_low`.
        # Monosemous words only (Gate 2): polysemous words must NEVER scavenge ungrounded cross-sense examples.
        if not is_poly and " " not in ft_low and not any(
            len(re.findall(r"[A-Za-z]+", str(r_ex or ""))) >= 5
            and str(r_ex or "").strip()[-1:] in ".?!"
            and (
                re.search(rf"\b{re.escape(ft_low)}\b", str(r_ex or "").lower())
                if canonical_pos == "adv"
                else (cls.text_contains_form(r_ex, ft_low) or cls.text_contains_form(r_ex, bw_low))
            )
            and re.sub(r"\s+", " ", str(r_ex or "").strip()).lower() != q_norm
            for r_ex, _, _ in raw_candidates
        ):
            try:
                for ch_ex in (cls.search_corpus_examples(ft_low, limit=8) or []):
                    ch_s = str(ch_ex or "").strip()
                    if ch_s and re.search(rf"\b{re.escape(ft_low)}\b", ch_s.lower()):
                        raw_candidates.append((ch_s, None, "corpus_fallback"))
            except Exception:
                pass

        if not raw_candidates:
            return clean_current, best_pattern, "none"

        st.current_example = current_example
        st.locked_sense = locked_sense
        st.t_s_idx = t_s_idx
        st.target_entry = target_entry
        st._gramexa_order_map = _gramexa_order_map
        st._ex_colloc_word = _ex_colloc_word
        st._has_curated_sense_sent = _has_curated_sense_sent
        st._sense_ex_pat_kws = _sense_ex_pat_kws
        st.bw_low = bw_low
        st.clean_current = clean_current
        st.ft_low = ft_low
        st.is_poly = is_poly
        st.q_alnum = q_alnum
        st.q_norm = q_norm
        st.raw_candidates = raw_candidates
        st.s_kws = s_kws
        return None

    @classmethod
    def _score_oald_example_candidates(cls, st: _ExampleSelectState) -> None:
        anchor = st.anchor
        anchor_type = st.anchor_type
        best_pattern = st.best_pattern
        canonical_pos = st.canonical_pos
        current_example = st.current_example
        definition = st.definition
        final_target = st.final_target
        has_uncountable_contrast_foil = st.has_uncountable_contrast_foil
        is_attributive_only_adj = st.is_attributive_only_adj
        is_copula_adj = st.is_copula_adj
        is_plural_noun = st.is_plural_noun
        locked_sense = st.locked_sense
        quote = st.quote
        t_s_idx = st.t_s_idx
        target_entry = st.target_entry
        _gramexa_order_map = st._gramexa_order_map
        _ex_colloc_word = st._ex_colloc_word
        _has_curated_sense_sent = st._has_curated_sense_sent
        _sense_ex_pat_kws = st._sense_ex_pat_kws
        bw_low = st.bw_low
        ft_low = st.ft_low
        is_poly = st.is_poly
        q_alnum = st.q_alnum
        q_norm = st.q_norm
        raw_candidates = st.raw_candidates
        s_kws = st.s_kws

        nlp = cls.get_spacy()
        if canonical_pos == "adv" and " " not in ft_low:
            t_forms = {ft_low}
        else:
            t_forms = {ft_low, bw_low} | set(cls.inflected_forms(bw_low)) | set(cls.inflected_forms(ft_low))
        if canonical_pos == "noun" and " " not in ft_low:
            t_forms = {
                f for f in t_forms
                if not (
                    f.endswith(("ed", "ing"))
                    and not bw_low.endswith(("ed", "ing"))
                    and not ft_low.endswith(("ed", "ing"))
                )
            }
        _best_pat_low = str(best_pattern or "").strip().lower()
        _verb_has_canonical_complement_pat = bool(
            canonical_pos == "verb"
            and any(v in _best_pat_low for v in ("to do something", "doing something", "that"))
        )
        _anc_in_quote = bool(
            anchor
            and q_norm
            and re.search(rf"\b{re.escape(str(anchor).strip().lower())}\w*\b", q_norm)
        )
        _t_forms_re_alt = "|".join(re.escape(f) for f in sorted(t_forms, key=len, reverse=True) if f)
        scored_exs: List[Tuple[int, str, Optional[str], str]] = []
        seen_ex_norm: Set[str] = set()
        _complete_map: Dict[str, bool] = {}

        tier_bonuses = {
            "pattern_bundle_gramexa": 40,
            "oald_ed_adj": 38,
            "sense_example": 36,
            "collocations_entry": 24,
            "pattern_bundle_sense_verb_colloc": 26,
            "collocation_anchor": 12,
            "pattern_bundle_colloinexa": 10,
            "corpus_fallback": 0,
            "collocations_corpus": -35,
        }

        # Curated `Sense.pattern_bundles` and `Sense.examples` that are guaranteed native to `locked_sense`
        _native_sense_ex_texts: Set[str] = set()
        if locked_sense:
            for _ne in (locked_sense.get("examples") or []):
                _ne_s = _ne.get("text") if isinstance(_ne, dict) else str(_ne or "")
                if _ne_s:
                    _native_sense_ex_texts.add(re.sub(r"\s+", " ", _ne_s).strip().lower())
            for _pb in cls.extract_sense_pattern_bundles(locked_sense, final_target, quote=quote or ""):
                if _pb.get("example"):
                    _native_sense_ex_texts.add(re.sub(r"\s+", " ", str(_pb["example"])).strip().lower())

        # Cross-Attested Everyday Collocation Voting Pool (from entry["collocations"] & cross_collocations)
        # Used strictly as a sense-safe preference signal on already sense-locked examples.
        _entry_colloc_votes: Set[str] = set()
        if target_entry:
            _colloc_items_pool: List[Dict[str, Any]] = []
            for _clist in (target_entry.get("collocations") or {}).values():
                for _cit in (_clist or []):
                    if isinstance(_cit, dict):
                        _colloc_items_pool.append(_cit)
            for _ccit in (target_entry.get("cross_collocations") or []):
                if isinstance(_ccit, dict):
                    _colloc_items_pool.append(_ccit)
            for _cit in _colloc_items_pool:
                if str(_cit.get("source") or "").strip().lower() == "corpus":
                    continue
                if (
                    _cit.get("pos")
                    and canonical_pos in ("noun", "verb", "adj", "adv")
                    and cls._pos_code(_cit["pos"]) != cls._pos_code(canonical_pos)
                ):
                    continue
                if canonical_pos == "verb" and _cit.get("syntax_role") in ("ed_adj", "ing_adj", "other_pos"):
                    continue
                _c_str = str(_cit.get("collocation") or "").strip().lower()
                for _cw in re.findall(r"[a-z]{4,}", _c_str):
                    if _cw not in (ft_low, bw_low) and _cw not in cls._ANCHOR_STOPWORDS:
                        _entry_colloc_votes.add(_cw)
                        _entry_colloc_votes.add(cls.lemma_of(_cw))

        for raw_ex, pat_hint, tier in raw_candidates:
            ex_clean = re.sub(r"\s*\(=[^)]*\)", "", str(raw_ex or "")).strip().strip('"').strip()
            ex_clean = re.sub(r"^Read in studio\s+", "", ex_clean, flags=re.IGNORECASE).strip()
            if not ex_clean:
                continue
            # Gate 2 Sense-Isolation Invariant: For polysemous words, candidates drawn from external compartments
            # (collocations, cross-collocations, thesaurus, language activator, or unverified current_example)
            # must not resolve to a conflicting sense in PedLex.
            ex_norm = re.sub(r"\s+", " ", ex_clean).lower()
            if is_poly and t_s_idx is not None and target_entry and ex_norm not in _native_sense_ex_texts:
                cand_s_idx = cls._lock_sense(target_entry, quote=ex_clean, target_pos=canonical_pos)
                if cand_s_idx is not None and cand_s_idx != t_s_idx:
                    continue
            # Filter out unedited BNC spoken transcript headers ('Male speaker ...', 'Female speaker ...')
            # and comma-heavy list enumerations ('piles of newspapers, heaps of books, manuscripts, labels, ...')
            if re.match(r"^(?:male|female|unidentified)\s+speaker\b", ex_clean, re.IGNORECASE):
                continue
            if ex_clean.count(",") >= 4:
                continue
            # Universal corpus hygiene for every non-native compartment (phrases[].examples, collocations,
            # cross-collocations, thesaurus, activator, scavenged fallbacks, upstream current_example).
            if cls._is_dirty_example(ex_clean):
                continue
            if tier == "collocations_corpus" and not cls._is_complete_finite_sentence(ex_clean):
                continue
            ex_norm = re.sub(r"\s+", " ", ex_clean).lower()
            if ex_norm == q_norm or ex_norm in seen_ex_norm:
                continue
            # Passage-copy guard: reject near-duplicates of the passage quote (punctuation/case variants,
            # or one sentence containing the other), which would turn the stem into a reading-memory test.
            ex_alnum = re.sub(r"[^a-z0-9 ]", "", ex_norm).strip()
            if q_alnum and ex_alnum and (
                ex_alnum == q_alnum
                or (len(q_alnum.split()) >= 6 and (q_alnum in ex_alnum or ex_alnum in q_alnum))
            ):
                continue
            # Must contain target word/expression
            _is_passive_3w_ex = False
            _passive_cop_matched = False
            if " " in ft_low:
                ft_parts = [
                    p for p in re.findall(r"[a-z]+", ft_low)
                    if p not in ("s", "sb", "sth", "somebody", "something", "one", "ones", "oneself", "your", "his", "her", "their", "my", "our", "its")
                ]
                if (
                    len(ft_parts) == 3
                    and ft_parts[0] in ("be", "get", "feel", "am", "is", "are", "was", "were", "been", "being")
                    and ft_parts[2] in ("with", "in", "to", "of", "on", "for", "from", "into", "at", "by", "about", "as", "against", "under", "over")
                ):
                    _is_passive_3w_ex = True
                    _passive_cop_matched = cls.text_contains_form(ex_clean, ft_parts[0])
                    if not _passive_cop_matched:
                        _v_lem_p = cls._surface_lemma(ft_parts[1]) or cls.lemma_of(ft_parts[1]) or ft_parts[1]
                        ft_parts = [_v_lem_p, ft_parts[2]]
                if ft_parts:
                    if not all(cls.text_contains_form(ex_clean, p) for p in ft_parts):
                        continue
                    if len(ft_parts) >= 2:
                        ex_toks = re.findall(r"[a-z]+", ex_norm)
                        f_set = {ft_parts[0]} | set(cls.inflected_forms(ft_parts[0]))
                        l_set = {ft_parts[-1]} | set(cls.inflected_forms(ft_parts[-1]))
                        _extra_particles = {
                            "out", "in", "up", "down", "off", "on", "away", "back", "over", "into",
                            "from", "with", "for", "to", "of", "at", "by", "about", "against", "through", "around", "aside", "apart"
                        } - set(ft_parts)
                        _valid_mw_ex = False
                        for i_f, tk_f in enumerate(ex_toks):
                            if tk_f in f_set:
                                for i_l in range(i_f + 1, min(len(ex_toks), i_f + len(ft_parts) + 4)):
                                    if ex_toks[i_l] in l_set:
                                        mid_w = set(ex_toks[i_f + 1 : i_l]) - set(ft_parts)
                                        if not (mid_w & _extra_particles):
                                            _valid_mw_ex = True
                                            break
                            if _valid_mw_ex:
                                break
                        if not _valid_mw_ex:
                            continue
            else:
                if canonical_pos == "noun":
                    if not any(re.search(rf"\b{re.escape(nf)}\b", ex_norm) for nf in t_forms):
                        continue
                elif canonical_pos == "adv":
                    if not re.search(rf"\b{re.escape(ft_low)}\b", ex_norm):
                        continue
                elif not (cls.text_contains_form(ex_clean, ft_low) or cls.text_contains_form(ex_clean, bw_low)):
                    continue
                if canonical_pos == "verb" and ft_low == bw_low and not current_example and quote:
                    _has_non_noun_exact = any(
                        re.search(rf"\b{re.escape(ft_low)}\b", str(r_ex or "").lower())
                        and not re.search(rf"\b(?:a|an|the|his|her|their|its|my|our|your|this|that)\s+{re.escape(ft_low)}\b", str(r_ex or "").lower())
                        and re.sub(r"\s+", " ", str(r_ex or "").strip()).lower() != q_norm
                        for r_ex, _, _ in raw_candidates
                    )
                    if _has_non_noun_exact and not re.search(rf"\b{re.escape(ft_low)}\b", ex_norm):
                        continue

            if anchor and anchor_type == "partitive":
                anc_req = str(anchor).strip().lower()
                if anc_req and not re.search(rf"\b{re.escape(anc_req)}\w*\b", ex_norm):
                    continue

            seen_ex_norm.add(ex_norm)
            sc = tier_bonuses.get(tier, 15)
            if tier == "pattern_bundle_gramexa" and ex_norm in _gramexa_order_map:
                sc += max(0, 18 - _gramexa_order_map[ex_norm] * 6)
            if _best_pat_low:
                _pat_hint_low = str(pat_hint or "").strip().lower()
                if _pat_hint_low == _best_pat_low:
                    sc += 30
                elif (
                    _verb_has_canonical_complement_pat
                    and "to do something" in _best_pat_low
                    and _t_forms_re_alt
                    and re.search(rf"\b(?:{_t_forms_re_alt})\b(?:\s+[a-z']+){{1,4}}\s+to\s+[a-z]{{2,}}\b", ex_norm)
                ):
                    sc += 30

            # Concrete Noun Metaphorical-Idiom Guard:
            # For concrete physical nouns (e.g. 'torch'), penalize external collocation examples
            # using 'target_word of <noun>' (e.g. 'carry the torch of freedom') so the locked sense's
            # literal finite example ('We shone our torches around the cavern.') wins.
            if (
                canonical_pos == "noun"
                and tier in ("collocations_entry", "cross_collocations")
                and re.search(rf"\b(?:{'|'.join(re.escape(f) for f in t_forms)})\s+of\s+[a-z]+\b", ex_norm)
                and (cls.get_wordnet_supersenses(bw_low, pos="n") & {"noun.artifact", "noun.person", "noun.animal", "noun.plant", "noun.food"})
                and not re.search(r"\b(?:symbol|idea|series|amount|group|kind|type|piece)\b", (definition or "").lower())
            ):
                sc -= 140

            # Collocational Anchor Boost: Prioritize candidate examples containing the target's authentic collocational anchor
            # (inflection-bounded match: 'care' must not match 'career', 'art' must not match 'article')
            if anchor and str(anchor).strip().lower() not in cls._ANCHOR_STOPWORDS:
                anc_check = str(anchor).strip().lower()
                if re.search(rf"\b{re.escape(anc_check)}(?:s|es|ed|d|ing|er|ers|est)?\b", ex_norm):
                    if _verb_has_canonical_complement_pat and anchor_type == "object" and not _anc_in_quote:
                        sc += 10
                    else:
                        sc += 60

            # Cross-Attested Everyday Collocation Bonus on sense-verified examples
            if _entry_colloc_votes and tier in (
                "sense_example", "pattern_bundle_gramexa", "grammar_boxes",
                "pattern_bundle_sense_verb_colloc",
            ):
                _ex_toks_4 = {
                    w for w in re.findall(r"[a-z]{4,}", ex_norm)
                    if w not in (ft_low, bw_low) and w not in cls._ANCHOR_STOPWORDS
                }
                _colloc_hits = (_ex_toks_4 | {cls.lemma_of(w) for w in _ex_toks_4}) & _entry_colloc_votes
                if _colloc_hits:
                    sc += 36
                    if any(
                        int((cls.get_ldoce_entry(cw) or {}).get("core_level") or 0) >= 2
                        for cw in _colloc_hits
                    ):
                        sc += 16

            # Exact inflected form preference (especially for plural nouns or participial adjectives/verbs)
            if re.search(rf"\b{re.escape(ft_low)}\b", ex_norm):
                sc += 35 if (is_plural_noun or ft_low != bw_low) else 28
            elif is_plural_noun or canonical_pos == "verb":
                sc -= 25
                if canonical_pos == "verb" and ft_low == bw_low and re.search(rf"\b{re.escape(ft_low)}\b", q_norm):
                    if not re.search(rf"\b{re.escape(ft_low)}s?\b", ex_norm):
                        sc -= 65

            # Parse with spaCy to score clause completeness & syntactic role around target word
            try:
                doc = nlp(ex_clean) if nlp else None
            except Exception:
                doc = None

            if doc is not None:
                alpha_toks = [t for t in doc if t.is_alpha]
                n_words = len(alpha_toks)
                has_end_punct = ex_clean[-1:] in ".?!"
                has_finite_verb = any(
                    (
                        t.pos_ in ("VERB", "AUX")
                        and (
                            t.tag_ in ("VBD", "VBP", "VBZ", "MD")
                            or (
                                t.dep_ in ("ROOT", "relcl", "ccomp", "advcl", "conj")
                                and (
                                    t.tag_ == "VB"
                                    or any(c.dep_ in ("nsubj", "nsubjpass", "aux", "auxpass", "expl") for c in t.children)
                                )
                            )
                        )
                    ) or (
                        t.dep_ == "ROOT" and any(c.dep_ in ("nsubj", "nsubjpass") for c in t.children)
                    ) or (
                        t.dep_ == "amod"
                        and t.head.dep_ == "ROOT"
                        and t.head.pos_ in ("NOUN", "PROPN")
                        and (t.i > t.head.i)
                        and any(c.dep_ in ("prep", "advmod", "npadvmod") for c in t.children)
                    )
                    for t in doc
                )
                if has_end_punct and has_finite_verb and n_words >= 3:
                    sc += 75
                    _complete_map[ex_clean] = True
                elif not has_finite_verb or n_words < 3:
                    sc -= 140  # Strict penalty against verbless NP/PP fragments ('earthy language', 'a team of experts')
                elif not has_end_punct:
                    sc -= 20  # Mild penalty for finite clauses merely missing trailing period
                if 6 <= n_words <= 22:
                    sc += 15

                # Upstream Clean Example Hygiene: down-rank conversational openers and spaced-hyphen artifacts
                if re.match(
                    r"^(?:anyway|well|oh|hey|look|listen|yeah|yes|no|sure|okay|ok|you know|i mean|by the way)\b\s*,",
                    ex_clean,
                    re.IGNORECASE,
                ):
                    sc -= 35
                if re.search(r"\b[a-z]+\s+-\s+[a-z]+\b", ex_clean, re.IGNORECASE):
                    sc -= 12

                # Find target token (or hyphenated compound span) in `doc`
                t_start_i, t_end_i, t_tok = (None, None, None)
                if " " not in ft_low:
                    t_start_i, t_end_i, t_tok = cls._find_target_span_in_doc(
                        doc, ft_low, base_str=bw_low, t_forms=t_forms
                    )
                if t_tok is not None:
                    if canonical_pos == "adj":
                        eff_head = t_tok.head
                        while (
                            eff_head is not None
                            and eff_head.dep_ == "conj"
                            and eff_head.head.pos_ == "ADJ"
                            and eff_head.head != eff_head
                        ):
                            eff_head = eff_head.head
                        if eff_head is not None and eff_head.pos_ == "ADJ" and eff_head.head != eff_head:
                            eff_head = eff_head.head
                        if anchor_type == "verb_copula" and anchor:
                            if (
                                eff_head is not None
                                and eff_head.pos_ in ("VERB", "AUX")
                                and eff_head.lemma_.lower() == str(anchor).lower()
                            ):
                                sc += 55
                            elif (
                                t_tok.dep_ in ("acomp", "oprd", "ccomp", "xcomp", "conj")
                                and eff_head is not None
                                and eff_head.pos_ in ("VERB", "AUX")
                            ):
                                sc += 25
                            elif t_tok.dep_ == "amod":
                                sc -= 30
                        elif is_copula_adj or anchor_type == "prep":
                            if t_tok.dep_ in ("acomp", "ROOT", "attr", "oprd", "conj") or any(c.dep_ == "prep" for c in t_tok.children):
                                sc += 45
                                if anchor_type == "prep" and anchor and any(
                                    c.dep_ == "prep" and c.i > t_tok.i and c.text.lower() == str(anchor).lower()
                                    for c in t_tok.children
                                ):
                                    sc += 35
                            elif t_tok.dep_ == "amod":
                                sc -= 20
                        else:
                            # Canonical pre-nominal `Adj + Noun` (`... their ____ achievement`, `... an ____ opportunity`, `... the ____ task`)
                            t_left_idx = t_start_i if t_start_i is not None else t_tok.i
                            if (
                                t_tok.dep_ in ("amod", "conj")
                                and eff_head is not None
                                and eff_head.pos_ in ("NOUN", "PROPN")
                                and t_left_idx < eff_head.i
                            ):
                                sc += 55
                                if any(c.dep_ in ("det", "poss") and c.i < t_left_idx for c in eff_head.children):
                                    sc += 15

                                # Adjective Collocation Head Noun CEFR Gate (Accessibility & SLA Scaffolding):
                                # When an adjective modifies a head noun, the noun must be cognitively accessible.
                                # A familiar head noun (L_noun <= L_target, e.g. 'compulsory education') receives a +35 bonus.
                                # An overly difficult / specialized ESP noun (L_noun > L_target, e.g. 'compulsory redundancy' C1 vs B2)
                                # imposes cognitive overload and domain ambiguity, incurring a -50 penalty.
                                _head_lem = eff_head.lemma_.lower()
                                _t_cefr_lvl = cls.get_word_cefr(bw_low) or cls.get_word_cefr(ft_low) or "B1"
                                _head_cefr_lvl = cls.get_word_cefr(_head_lem) or cls.get_word_cefr(eff_head.text.lower()) or "B1"
                                _cefr_rank_map = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
                                _t_cefr_rank = _cefr_rank_map.get(_t_cefr_lvl, 3)
                                _head_cefr_rank = _cefr_rank_map.get(_head_cefr_lvl, 3)
                                if _head_cefr_rank <= _t_cefr_rank:
                                    sc += 35
                                elif _head_cefr_rank > _t_cefr_rank:
                                    sc -= 50
                            elif eff_head is not None and eff_head.pos_ in ("NOUN", "PROPN") and t_left_idx > eff_head.i:
                                # Postpositive adjective phrase ('an achievement unparalleled in sporting history')
                                sc -= 35
                            elif t_tok.dep_ in ("acomp", "ROOT", "oprd") and not any(c.dep_ == "prep" for c in t_tok.children):
                                # Bare predicative ('The work was tiring and tedious') is weaker than attributive 'Adj + Noun'
                                sc -= 35 if (anchor_type == "modified_noun" or is_attributive_only_adj) else 15
                    elif canonical_pos == "noun":
                        if (
                            t_tok.pos_ in ("VERB", "AUX", "ADJ", "ADV")
                            or t_tok.tag_ in ("VBD", "VBG", "VBN", "VBP", "VBZ", "JJ", "JJR", "JJS")
                            or t_tok.dep_ == "amod"
                        ):
                            sc -= 140
                        elif " " not in ft_low and t_tok.dep_ == "compound" and t_tok.head.pos_ in ("NOUN", "PROPN") and t_tok.i < t_tok.head.i:
                            sc -= 65
                        else:
                            if any(c.dep_ == "conj" for c in t_tok.children):
                                sc -= 25
                            _SUPPORT_VERBS_NOUN = {
                                "make", "take", "give", "pay", "hold", "lose", "gain", "keep",
                                "put", "set", "bear", "lay", "draw", "reach", "strike", "pose", "stand",
                            }
                            if t_tok.dep_ in ("dobj", "obj") and t_tok.head.pos_ == "VERB":
                                v_lem_n = t_tok.head.lemma_.lower()
                                if v_lem_n not in cls._DELEXICAL_VERBS or v_lem_n in _SUPPORT_VERBS_NOUN:
                                    sc += 45
                            elif t_tok.dep_ in ("nsubj", "nsubjpass") and t_tok.head.pos_ in ("VERB", "AUX") and t_tok.head.lemma_.lower() not in cls._DELEXICAL_VERBS:
                                sc += 35
                            if any(c.dep_ in ("amod", "prep") for c in t_tok.children):
                                sc += 20
                            # C1: Shell noun complementation (`N + to + V`, `N + of + V-ing`, `N + that + clause`)
                            if anchor_type == "shell_to_do" or (best_pattern and "to do" in best_pattern.lower()):
                                if re.search(rf"\b{re.escape(t_tok.text.lower())}\b(?:\s+[a-z]+){{0,3}}\s+to\s+[a-z]{{2,}}\b", ex_norm):
                                    sc += 65
                                else:
                                    sc -= 40
                            elif anchor_type == "shell_of_doing" or (best_pattern and "doing" in best_pattern.lower()):
                                if re.search(rf"\b{re.escape(t_tok.text.lower())}\b(?:\s+[a-z]+){{0,2}}\s+[a-z]+\s+[a-z]{{2,}}ing\b", ex_norm):
                                    sc += 65
                                else:
                                    sc -= 40
                            elif anchor_type == "shell_that":
                                if re.search(rf"\b{re.escape(t_tok.text.lower())}\b(?:\s+[a-z]+){{0,2}}\s+that\s+[a-z]+\b", ex_norm):
                                    sc += 65
                                else:
                                    sc -= 40
                            # C3/C4: Directional prepositional valency (`target + prep` vs `prep + target`)
                            if anchor and anchor_type == "prep":
                                anc_p = str(anchor).strip().lower()
                                _bp_low = str(best_pattern or "").strip().lower()
                                _bp_has_pre_prep = bool(
                                    _bp_low
                                    and re.search(
                                        rf"\b{re.escape(anc_p)}\s+(?:(?:a|an|the|a\(n\)|his|her|their|our|my|your|its)\s+)?(?:{re.escape(ft_low)}|{re.escape(bw_low)})\b",
                                        _bp_low,
                                    )
                                )
                                _req_prep_dir = (
                                    "pre"
                                    if (
                                        _bp_low.startswith(anc_p + " ")
                                        or _bp_has_pre_prep
                                        or (
                                            q_norm
                                            and re.search(rf"\b{re.escape(anc_p)}\s+(?:(?:a|an|the|his|her|their|our|my|your|its)\s+)?{re.escape(ft_low)}\b", q_norm)
                                            and not re.search(rf"\b{re.escape(ft_low)}\s+{re.escape(anc_p)}\b", q_norm)
                                        )
                                    )
                                    else "post"
                                )
                                if cls._example_attests_prep_valency(ex_clean, ft_low, anc_p, prep_dir=_req_prep_dir):
                                    sc += 55
                                elif _req_prep_dir == "post" and any(c.dep_ == "prep" and c.i > t_tok.i and c.text.lower() != anc_p for c in t_tok.children):
                                    # Example attests a different post-nominal valency preposition (e.g. 'rise to')
                                    sc += 30
                            if has_uncountable_contrast_foil and not is_plural_noun:
                                if any(c.dep_ == "det" and c.text.lower() in ("a", "an", "each", "every") for c in t_tok.children):
                                    sc += 25
                    elif canonical_pos == "verb":
                        _is_postnom_root_verb = (
                            t_tok.dep_ == "amod"
                            and t_tok.head.dep_ == "ROOT"
                            and t_tok.head.pos_ in ("NOUN", "PROPN")
                            and t_tok.i > t_tok.head.i
                        )
                        if t_tok.pos_ in ("NOUN", "PROPN") and (
                            t_tok.dep_ in ("pobj", "dobj", "nsubj", "attr", "compound", "nmod")
                            or any(c.dep_ in ("det", "poss") for c in t_tok.children)
                        ):
                            sc -= 220 if any(c.dep_ in ("det", "poss") for c in t_tok.children) else 180
                        elif t_tok.dep_ == "amod" and not _is_postnom_root_verb:
                            sc -= 120 if ft_low == bw_low else 45
                        else:
                            has_post_to_inf = (
                                any((c.dep_ == "xcomp" or c.text.lower() == "to") and c.i > t_tok.i for c in t_tok.children)
                                or bool(re.search(rf"\b{re.escape(t_tok.text.lower())}\s+to\s+[a-z]+\b", ex_norm))
                            )
                            if has_post_to_inf:
                                if best_pattern and "to do" in best_pattern.lower():
                                    sc += 55
                                else:
                                    sc += 25
                            elif best_pattern and "to do" in best_pattern.lower():
                                sc -= 45
                            if anchor_type == "prep" and anchor and re.search(rf"\b{re.escape(anchor.lower())}\b", ex_norm):
                                sc += 50
                            has_ex_dobj = any(
                                c.dep_ in ("dobj", "obj") and c.pos_ in ("NOUN", "PROPN", "PRON") and c.i > t_tok.i
                                for c in t_tok.children
                            )
                            has_ex_lex_dobj = any(
                                c.dep_ in ("dobj", "obj") and c.pos_ in ("NOUN", "PROPN") and c.i > t_tok.i
                                for c in t_tok.children
                            )
                            has_fronted_wh_dobj = (
                                ex_clean.endswith("?")
                                and not has_ex_dobj
                                and any(c.dep_ in ("dobj", "obj") and c.i < t_tok.i for c in t_tok.children)
                            )
                            if has_fronted_wh_dobj:
                                sc -= 45
                            is_ex_passive = any(c.dep_ in ("auxpass", "nsubjpass") for c in t_tok.children)
                            has_fronted_rel_dobj = (
                                not has_ex_dobj
                                and not is_ex_passive
                                and (
                                    t_tok.dep_ == "relcl"
                                    or any(c.dep_ in ("dobj", "obj") and c.i < t_tok.i for c in t_tok.children)
                                )
                            )
                            if has_fronted_rel_dobj and anchor_type == "object":
                                sc -= 40
                            has_ex_active_subj = _is_postnom_root_verb or any(
                                c.dep_ == "nsubj" and c.pos_ in ("NOUN", "PROPN")
                                for c in (list(t_tok.children) + (list(t_tok.head.children) if t_tok.dep_ == "xcomp" else []))
                            )
                            if anchor_type == "sb_to_do":
                                if re.search(rf"\b{re.escape(t_tok.text.lower())}\s+(?:[a-z]+\s+){{1,3}}to\s+[a-z]+\b", ex_norm):
                                    sc += 65
                                elif not has_post_to_inf:
                                    sc -= 45
                            elif anchor_type == "verb_subject":
                                if not has_ex_dobj and not is_ex_passive and has_ex_active_subj:
                                    sc += 55
                                elif has_ex_dobj or is_ex_passive:
                                    sc -= 30
                            elif anchor_type == "object":
                                if has_ex_lex_dobj:
                                    sc += 55
                                elif not has_ex_dobj and not is_ex_passive:
                                    sc -= 35
                            else:
                                if has_ex_lex_dobj:
                                    sc += 40
                                elif ft_low != bw_low and is_ex_passive:
                                    sc += 40
                    elif canonical_pos == "adv":
                        if t_tok.dep_ in ("acomp", "attr", "nsubj", "dobj", "pobj") or (
                            t_tok.head.lemma_.lower() == "be"
                            and not any(c.dep_ in ("acomp", "attr") and c != t_tok for c in t_tok.head.children)
                        ):
                            sc -= 90
                        else:
                            _adv_h = t_tok.head
                            _is_sent_initial_discourse = (
                                (
                                    t_tok.i == 0
                                    or getattr(t_tok, "is_sent_start", False)
                                    or (t_tok.i > 0 and doc[t_tok.i - 1].text in (".", "!", "?", ";"))
                                )
                                and t_tok.i + 1 < len(doc)
                                and doc[t_tok.i + 1].text in (",", ";")
                            )
                            # Detect `be/get + Adv + VBN` stative/adjectival participle ("are happily married")
                            _is_be_adv_vbn = bool(
                                _adv_h is not None
                                and _adv_h.tag_ == "VBN"
                                and t_tok.i < _adv_h.i
                                and (
                                    any(c.lemma_.lower() in ("be", "get", "seem", "look", "remain") and c.dep_ in ("aux", "auxpass") for c in _adv_h.children)
                                    or (_adv_h.dep_ in ("acomp", "amod", "oprd") and _adv_h.head.lemma_.lower() in ("be", "get", "seem", "look", "remain"))
                                )
                            )
                            if anchor_type == "discourse":
                                if _is_sent_initial_discourse:
                                    sc += 65
                                elif t_tok.i > 0 and doc[t_tok.i - 1].text in (",", ";", "—", "-"):
                                    sc += 45
                            elif anchor_type == "modifies_adj":
                                if (
                                    t_tok.dep_ == "advmod"
                                    and _adv_h is not None
                                    and (_adv_h.pos_ in ("ADJ", "ADV") or _is_be_adv_vbn)
                                    and _adv_h.lemma_.lower() not in cls._ANCHOR_STOPWORDS
                                ):
                                    sc += 60
                                    if _adv_h.text[:1].isupper() and _adv_h.i > 0:
                                        sc -= 35
                                elif t_tok.i + 1 < len(doc) and doc[t_tok.i + 1].pos_ == "ADJ":
                                    sc += 50
                                    if doc[t_tok.i + 1].text[:1].isupper():
                                        sc -= 35
                                elif _adv_h is not None and _adv_h.pos_ == "VERB" and not _is_be_adv_vbn:
                                    sc -= 20
                            elif anchor_type == "modifies_verb":
                                if _is_be_adv_vbn:
                                    sc -= 40
                                elif _is_sent_initial_discourse:
                                    sc -= 30
                                elif (
                                    _adv_h is not None
                                    and _adv_h.pos_ == "VERB"
                                    and _adv_h.lemma_.lower() not in cls._ANCHOR_STOPWORDS
                                ):
                                    sc += 60
                                    if any(c.dep_ == "prep" and c.i > t_tok.i for c in _adv_h.children):
                                        sc += 15
                                elif t_tok.i > 0 and doc[t_tok.i - 1].pos_ == "VERB" and doc[t_tok.i - 1].lemma_.lower() not in cls._ANCHOR_STOPWORDS:
                                    sc += 45
                            else:
                                if (
                                    (t_tok.dep_ == "advmod" and _adv_h is not None and _adv_h.pos_ in ("VERB", "ADJ") and _adv_h.lemma_.lower() not in cls._ANCHOR_STOPWORDS)
                                    or (t_tok.i > 0 and doc[t_tok.i - 1].pos_ in ("ADJ", "VERB") and doc[t_tok.i - 1].lemma_.lower() not in cls._ANCHOR_STOPWORDS)
                                ):
                                    sc += 45
                                    if _adv_h is not None and _adv_h.pos_ == "ADJ" and _adv_h.text[:1].isupper() and _adv_h.i > 0:
                                        sc -= 30

            # Anchor & pattern alignment
            if anchor and anchor_type not in ("contextual", None):
                anc_l = str(anchor).strip().lower()
                if anc_l:
                    if anchor_type == "prep" and canonical_pos == "noun":
                        anc_match = (
                            cls._example_attests_prep_valency(ex_clean, ft_low, anc_l, prep_dir="post")
                            or cls._example_attests_prep_valency(ex_clean, ft_low, anc_l, prep_dir="pre")
                        )
                    elif anchor_type == "prep":
                        anc_match = bool(re.search(rf"\b{re.escape(anc_l)}\b", ex_norm))
                    else:
                        anc_match = bool(re.search(rf"\b{re.escape(anc_l)}(?:s|es|ed|d|ing|er|ers|est)?\b", ex_norm)) or cls.text_contains_form(ex_clean, anc_l)
                    if anc_match:
                        sc += 30
            if pat_hint and best_pattern and pat_hint == best_pattern:
                sc += 15
            if tier in ("collocations_corpus", "collocations_entry") and s_kws:
                _ex_kws = {
                    w for w in re.findall(r"[a-z]{4,}", ex_norm)
                    if w not in (ft_low, bw_low) and w not in cls._ANCHOR_STOPWORDS
                }
                sc += min(24, len(_ex_kws & s_kws) * 8)

            # 3-Signal Collocate Preference (Sense-Example Bridge + CEFR/Core3000 + Anti-Generic Guard)
            _c_head = _ex_colloc_word.get(ex_norm)
            if tier in ("collocations_corpus", "collocations_entry", "cross_collocations") and _c_head:
                _c_lem = cls.lemma_of(_c_head)
                if _c_head in _sense_ex_pat_kws or _c_lem in _sense_ex_pat_kws:
                    sc += 35 if not _has_curated_sense_sent else 10
                _GENERIC_LOW_INFO_COLLOCATES = {
                    "time", "thing", "way", "part", "man", "woman", "people", "person", "place",
                    "case", "point", "day", "year", "life", "world", "work", "material", "stuff",
                    "kind", "sort", "type", "make", "get", "have", "take", "give", "do", "put",
                    "go", "come", "be", "good", "bad", "big", "small", "great", "new", "old",
                    "high", "low", "long", "short",
                }
                if _c_lem in _GENERIC_LOW_INFO_COLLOCATES or _c_head in _GENERIC_LOW_INFO_COLLOCATES:
                    sc -= 6
                else:
                    _c_cefr = cls.get_word_cefr(_c_lem) or cls.get_word_cefr(_c_head) or ""
                    _c_ent = cls.get_ldoce_entry(_c_lem) or cls.get_ldoce_entry(_c_head) or {}
                    _c_core = int(_c_ent.get("core_level") or 0)
                    if _c_core >= 2:
                        sc += 6
                    elif _c_core == 1:
                        sc += 3
                    _c_rank = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}.get(_c_cefr, 0)
                    if _c_rank in (2, 3):
                        sc += 6
                    elif _c_rank == 4:
                        sc += 3
                    elif _c_rank == 5:
                        sc -= 10
                    elif _c_rank >= 6:
                        sc -= 18

            scored_exs.append((sc, ex_clean, pat_hint, tier))

        st._complete_map = _complete_map
        st.scored_exs = scored_exs
        st.t_forms = t_forms

    @classmethod
    def _select_and_sync_winning_example(cls, st: _ExampleSelectState) -> Tuple[Optional[str], Optional[str], str]:
        best_pattern = st.best_pattern
        canonical_pos = st.canonical_pos
        final_target = st.final_target
        locked_sense = st.locked_sense
        quote = st.quote
        _complete_map = st._complete_map
        bw_low = st.bw_low
        clean_current = st.clean_current
        ft_low = st.ft_low
        scored_exs = st.scored_exs
        t_forms = st.t_forms

        if not scored_exs:
            return clean_current, best_pattern, "none"

        scored_exs.sort(key=lambda x: x[0], reverse=True)
        win_score, win_ex, win_pat, win_tier = scored_exs[0]
        _CURATED_SENSE_TIERS = {
            "pattern_bundle_gramexa",
            "grammar_boxes",
            "sense_example",
            "pattern_bundle_native",
            "pattern_bundle_sense_verb_colloc",
        }
        def _is_rich_noun_np(ex_str: str, tier_str: str) -> bool:
            return (
                canonical_pos == "noun"
                and tier_str in _CURATED_SENSE_TIERS
                and len(ex_str.split()) >= 3
                and bool(re.search(rf"\b{re.escape(ft_low)}\w*\s+(?:of|on|to|for|from|with|against|into)\b|\b[a-z]{{3,}}\s+{re.escape(ft_low)}\b", ex_str.lower()))
            )

        # Quality floor: a complete finite clause always outranks a verbless fragment,
        # EXCEPT when `noun` already has a rich curated main-entry NP skeleton (e.g. 'an armed raid on a shop in Glasgow').
        if not _complete_map.get(win_ex):
            if _is_rich_noun_np(win_ex, win_tier):
                complete_fb = next((item for item in scored_exs if _complete_map.get(item[1]) and item[3] in _CURATED_SENSE_TIERS and item[0] >= 0), None)
            else:
                complete_fb = next((item for item in scored_exs if _complete_map.get(item[1])), None)
            if complete_fb is not None:
                win_score, win_ex, win_pat, win_tier = complete_fb
        if win_tier == "collocations_corpus":
            curated_fb = next(
                (item for item in scored_exs if item[3] in _CURATED_SENSE_TIERS and item[0] >= 0 and _complete_map.get(item[1])),
                None,
            ) or next(
                (item for item in scored_exs if item[0] >= 0 and _is_rich_noun_np(item[1], item[3])),
                None,
            )
            if curated_fb is not None:
                win_score, win_ex, win_pat, win_tier = curated_fb

        # Synchronize `best_pattern` with `win_ex`: if `best_pattern` was a `colloinexa` binomial or a fragment-only
        # pattern whose lexical words/prepositions/infinitive complements do not appear in `win_ex`, update or clear `best_pattern`
        def _pattern_matches_example(pat_str: Optional[str], ex_str: Optional[str]) -> bool:
            if not pat_str or not ex_str:
                return False
            p_c = re.sub(r"\[.*?\]|\(.*?\)", "", pat_str).strip().lower()
            ex_l = ex_str.lower()
            # 1. Multi-word phrase targets must have all phrase particles preserved in `pat_str`
            if " " in ft_low:
                ft_parts = [p for p in re.findall(r"[a-z]+", ft_low) if p not in ("sb", "sth", "somebody", "something", "one", "ones")]
                if not all(re.search(rf"\b{re.escape(p)}\b", p_c) for p in ft_parts):
                    return False
            # 2. Infinitive complement (`to do something`) must appear AFTER the target in `ex_str`
            if re.search(r"\bto\s+do\b", p_c):
                last_t = ft_low.split()[-1] if ft_low else bw_low
                last_forms = {last_t} | set(cls.inflected_forms(last_t))
                if not any(
                    re.search(rf"\b{re.escape(lf)}\b(?:\s+[a-z]+){{0,3}}\s+to\s+[a-z]+\b", ex_l)
                    for lf in last_forms if lf
                ):
                    return False
            # 3. Trailing preposition in `pat_str` (`clutter of`, `exposure to`) must directionally attach AFTER the target in `ex_str`
            p_no_inf = re.sub(r"\bto\s+do(?:\s+something|\s+somebody)?\b", "", p_c).strip()
            m_trail_p = re.search(r"\b(of|for|in|to|on|with|from|into|about|against|over|under|between|at|by|upon|towards)$", p_no_inf)
            if m_trail_p:
                prep_w = m_trail_p.group(1)
                last_t = ft_low.split()[-1] if ft_low else bw_low
                if prep_w != last_t and not cls._example_attests_prep_valency(ex_str, last_t, prep_w, prep_dir="post"):
                    return False
            # 4. Content words in `pat_str` (respecting slash alternatives like `importance/significance`) must appear in `ex_str`
            _REFLEXIVE_PRONOUNS = frozenset({
                "myself", "yourself", "himself", "herself", "itself",
                "ourselves", "yourselves", "themselves", "oneself",
            })

            def _pw_matches(pw: str) -> bool:
                if pw in _REFLEXIVE_PRONOUNS:
                    return any(re.search(rf"\b{rf}\b", ex_l) for rf in _REFLEXIVE_PRONOUNS)
                return bool(re.search(rf"\b{re.escape(pw)}\w*\b", ex_l) or cls.text_contains_form(ex_str, pw))

            branches = (cls.clean_and_expand_pattern_slashes(p_c) if "/" in p_c else [p_c]) or [p_c]
            for br in branches:
                p_words = [
                    w for w in re.findall(r"[a-z]+", br)
                    if w not in ("something", "somebody", "someone", "sb", "sth", "do", "doing", "etc", "a", "an", "the", "one", "ones", "your", "his", "her", "their")
                    and w not in t_forms
                    and w not in set(ft_low.split())
                ]
                if not p_words or all(_pw_matches(pw) for pw in p_words):
                    return True
            return False

        synced_pattern = best_pattern
        if synced_pattern and win_ex and not _pattern_matches_example(synced_pattern, win_ex):
            if win_pat and _pattern_matches_example(win_pat, win_ex):
                synced_pattern = win_pat
            else:
                synced_pattern = None
                if locked_sense:
                    for pb_cand in cls.extract_sense_pattern_bundles(locked_sense, final_target, quote=quote or ""):
                        pb_p = pb_cand.get("pattern")
                        if pb_p and _pattern_matches_example(pb_p, win_ex):
                            synced_pattern = pb_p
                            break

        return win_ex, synced_pattern, win_tier

    # Backward compatibility aliases
    select_optimal_five_source_example = select_optimal_example
    select_optimal_six_source_example = select_optimal_example
