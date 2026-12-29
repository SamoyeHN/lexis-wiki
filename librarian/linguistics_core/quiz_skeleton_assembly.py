"""
Five-stage skeleton micro-task assembly pipeline extracted from QuizSkeletonFramesMixin.

Stages execute sequentially over `SkeletonContext` and `_AssemblyState` with explicit
read/write boundaries to prevent hidden cross-stage overwrites:
  1. `_stage1_resolve_example_and_anchor`: example hygiene, OALD 10 selection, anchor & pattern sync
  2. `_stage2_align_inflection_and_pattern`: inflection concordance, passive VBN, pattern slash norm
  3. `_stage3_build_slot_frame_and_stem`: `cloze_slot_frame` projection, roundtrip check, `stem_core`
  4. `_stage4_post_frame_double_key_gate`: post-frame `double_key_collision` exit gate
  5. `_stage5_render_skeleton_blueprint`: discriminator notes, anchor source, final blueprint dict
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .quiz_skeleton_context import CXN_ANCHOR_TYPES, SkeletonContext


@dataclass
class _AssemblyState:
    """Explicit cross-stage working state for `_assemble_skeleton_micro_task`."""
    frame_quote: Optional[str] = None
    is_attributive_only_adj: bool = False
    is_copula_adj: bool = False
    base_options: List[str] = field(default_factory=list)
    orig_inflection_desc: str = "base form"
    form_remap: Dict[str, str] = field(default_factory=dict)
    entry_base_word: str = ""
    other_batch_targets: Set[str] = field(default_factory=set)
    self_tokens_for_gate: Set[str] = field(default_factory=set)
    bad_bases: Set[str] = field(default_factory=set)
    filtered_base_dists: List[str] = field(default_factory=list)
    has_mixed_vc_initials: bool = False
    has_uncountable_contrast_foil: bool = False
    is_pure_uncountable_target: bool = False
    resolved_obj_anim: str = "[something]"
    cloze_slot_frame: Optional[str] = None
    is_bound_phrase_slot: bool = False
    task_parts: List[str] = field(default_factory=list)


class QuizSkeletonAssemblyMixin:
    @classmethod
    def _assemble_skeleton_micro_task(
        cls,
        ctx: SkeletonContext,
        used_distractors: Set[str],
        batch_target_words: Set[str],
        nlp: Any,
    ) -> Optional[Dict[str, Any]]:
        """
        Stage 4: Authentic Example Selection & Micro-Task Assembly.
        Orchestrates the 5-stage pipeline over `SkeletonContext` and `_AssemblyState`.
        """
        st = _AssemblyState(
            frame_quote=None if ctx.locked_sense else (ctx.it.get("quote") or ctx.it.get("raw_quote")),
        )
        cls._stage1_resolve_example_and_anchor(ctx, st, used_distractors, batch_target_words, nlp)
        cls._stage2_align_inflection_and_pattern(ctx, st, used_distractors, batch_target_words, nlp)
        cls._stage3_build_slot_frame_and_stem(ctx, st, used_distractors, nlp)
        cls._stage4_post_frame_double_key_gate(ctx, st, used_distractors)
        return cls._stage5_render_skeleton_blueprint(ctx, st)

    @classmethod
    def _stage1_resolve_example_and_anchor(
        cls,
        ctx: SkeletonContext,
        st: _AssemblyState,
        used_distractors: Set[str],
        batch_target_words: Set[str],
        nlp: Any,
    ) -> None:
        anchor = ctx.anchor
        anchor_type = ctx.anchor_type
        attested_adj_preps = ctx.attested_adj_preps
        best_pattern = ctx.best_pattern
        canonical_pos = ctx.canonical_pos
        causative_extraposition_pat = ctx.causative_extraposition_pat
        cxn_override_pat = ctx.cxn_override_pat
        dist_list = ctx.dist_list
        dist_meta = ctx.dist_meta
        dist_str = ctx.dist_str
        distractors = ctx.distractors
        distractors3 = ctx.distractors3
        final_options = ctx.final_options
        final_target = ctx.final_target
        it = ctx.it
        ldoce_cloze_frame = ctx.ldoce_cloze_frame
        ldoce_pattern_example = ctx.ldoce_pattern_example
        locked_sense = ctx.locked_sense
        pattern_anchor = ctx.pattern_anchor
        prep_obj = ctx.prep_obj
        quote_adj_is_attributive = ctx.quote_adj_is_attributive
        raw_options = ctx.raw_options
        raw_pos = ctx.raw_pos
        raw_w_item = ctx.raw_w_item
        skeleton_definition = ctx.skeleton_definition
        slot = ctx.slot
        slot_target = ctx.slot_target
        t_s_idx = ctx.t_s_idx
        target_entry = ctx.target_entry
        target_inflections_set = ctx.target_inflections_set
        w_lower = ctx.w_lower
        _cxn_anchor_types = CXN_ANCHOR_TYPES
        _frame_quote = st.frame_quote
        is_attributive_only_adj = st.is_attributive_only_adj
        is_copula_adj = st.is_copula_adj

        def _clear_and_refill_distractors(
            curr_distractors: List[str],
            curr_meta: Dict[str, str],
            extra_exclude: Optional[Set[str]] = None,
        ) -> Tuple[List[str], Dict[str, str]]:
            return cls._clear_and_refill_distractors(
                ctx, curr_distractors, curr_meta, used_distractors, extra_exclude=extra_exclude
            )

        # If a re-anchoring produced a new anchor, look up the PedLex sentence that
        # actually demonstrates this (target, anchor) pair within the locked sense.
        if anchor and not ldoce_pattern_example and anchor != pattern_anchor and anchor_type not in _cxn_anchor_types:
            ldoce_pattern_example = cls.ldoce_example_for_anchor(
                final_target,
                prep_obj if anchor_type == "partitive" else anchor,
                locked_sense=locked_sense,
                definition=it.get("definition"),
                quote=_frame_quote,
                pos=canonical_pos
            )

        # Fallback to the locked sense's own example if no anchor-specific example survived
        if not ldoce_pattern_example:
            ldoce_pattern_example = cls.ldoce_sense_example(
                final_target,
                pos=canonical_pos,
                definition=it.get("definition"),
                quote=_frame_quote,
                locked_sense=locked_sense
            )

        # Fallback to upstream-verified example_usage (or expression_definition_evidence for phrases
        # stored in PedLex sub-blocks/run-ons rather than top-level headwords)
        if not ldoce_pattern_example:
            upstream_ex = (it.get("example_usage") or "").strip().strip('"').strip()
            if upstream_ex:
                ldoce_pattern_example = upstream_ex
            elif canonical_pos in ("phrase", "idiom_slot"):
                _, expr_ex, _ = cls.expression_definition_evidence(
                    raw_w_item or final_target,
                    raw_pos,
                    context_sentence=it.get("quote")
                )
                if expr_ex:
                    ldoce_pattern_example = expr_ex.strip().strip('"').strip()

        # Universal corpus hygiene at the upstream example exit (phrases[].examples, anchor examples,
        # sense examples): if the chosen example is a dirty corpus artifact (e.g. glued 'DornanSanchez'),
        # fall through the remaining clean sources instead of slicing a frame from it.
        if ldoce_pattern_example and cls._is_dirty_example(ldoce_pattern_example):
            _clean_alt = None
            _alt_sources = [
                cls.ldoce_sense_example(
                    final_target,
                    pos=canonical_pos,
                    definition=it.get("definition"),
                    quote=_frame_quote,
                    locked_sense=locked_sense,
                ),
                (it.get("example_usage") or "").strip().strip('"').strip(),
            ]
            for _alt in _alt_sources:
                if _alt and not cls._is_dirty_example(_alt):
                    _clean_alt = _alt
                    break
            ldoce_pattern_example = _clean_alt

        # Co-variant Example Guard for Multi-Word Expressions:
        # If final_target is a multi-word expression (e.g. 'date back to' / 'date back', 'talk of') sharing a PedLex block
        # with a co-variant ('date from', 'talk ... out of'), ensure ldoce_pattern_example actually instantiates final_target
        # without inserting an unrelated particle/preposition.
        if ldoce_pattern_example and " " in final_target:
            ft_toks = [
                t for t in re.findall(r"[a-z]+", final_target.lower())
                if t not in {"s", "sb", "sth", "somebody", "something", "one", "ones", "oneself", "your", "his", "her", "their", "my", "our", "its"}
            ]
            if len(ft_toks) >= 2:
                def _mw_ex_matches(cand_s: str) -> bool:
                    c_low = (cand_s or "").lower()
                    req_parts = ft_toks
                    if (
                        len(ft_toks) == 3
                        and ft_toks[0] in ("be", "get", "feel", "am", "is", "are", "was", "were", "been", "being")
                        and ft_toks[2] in ("with", "in", "to", "of", "on", "for", "from", "into", "at", "by", "about", "as", "against", "under", "over")
                    ):
                        if not cls.text_contains_form(cand_s, ft_toks[0]):
                            _v_lem_p = cls._surface_lemma(ft_toks[1]) or cls.lemma_of(ft_toks[1]) or ft_toks[1]
                            req_parts = [_v_lem_p, ft_toks[2]]
                    if not all(cls.text_contains_form(cand_s, tk) for tk in req_parts):
                        return False
                    c_toks = re.findall(r"[a-z]+", c_low)
                    f_set = {req_parts[0]} | set(cls.inflected_forms(req_parts[0]))
                    l_set = {req_parts[-1]} | set(cls.inflected_forms(req_parts[-1]))
                    _extra_p = {
                        "out", "in", "up", "down", "off", "on", "away", "back", "over", "into",
                        "from", "with", "for", "to", "of", "at", "by", "about", "against", "through", "around", "aside", "apart"
                    } - set(req_parts)
                    for i_f, tk_f in enumerate(c_toks):
                        if tk_f in f_set:
                            for i_l in range(i_f + 1, min(len(c_toks), i_f + len(req_parts) + 4)):
                                if c_toks[i_l] in l_set:
                                    if not ((set(c_toks[i_f + 1 : i_l]) - set(req_parts)) & _extra_p):
                                        return True
                    return False

                if not _mw_ex_matches(ldoce_pattern_example):
                    replacement_ex = None
                    upstream_ex_cand = (it.get("example_usage") or "").strip().strip('"').strip()
                    if (
                        upstream_ex_cand
                        and upstream_ex_cand.lower() != (it.get("quote") or "").strip().lower()
                        and _mw_ex_matches(upstream_ex_cand)
                    ):
                        replacement_ex = upstream_ex_cand
                    if not replacement_ex:
                        for raw_ex in ((locked_sense or {}).get("examples") or []):
                            ex_txt = (raw_ex.get("text") if isinstance(raw_ex, dict) else str(raw_ex or "")).strip()
                            if ex_txt and ex_txt.lower() != (it.get("quote") or "").strip().lower():
                                if _mw_ex_matches(ex_txt):
                                    replacement_ex = ex_txt
                                    break
                    if not replacement_ex:
                        corpus_hits = cls.search_corpus_examples(final_target, limit=5)
                        for ch in (corpus_hits or []):
                            if ch.strip().lower() != (it.get("quote") or "").strip().lower():
                                if cls._is_dirty_example(ch):
                                    continue
                                if raw_pos in ("phrasal verb", "verb") and re.search(
                                    rf"\b(?:a|an|the|one|major|key|main|important|crucial|decisive)\s+{re.escape(ft_toks[0])}\b",
                                    ch.lower(),
                                ):
                                    continue
                                if _mw_ex_matches(ch):
                                    replacement_ex = ch
                                    break
                    ldoce_pattern_example = replacement_ex

        # Pre-compute syntactic slot flags (copular/attributive adjective & noun countability)
        # so Five-Source Optimal Example Pre-Selection and Direct Example-to-Frame Slicing honor them.
        is_copula_adj = False
        is_attributive_only_adj = False
        if canonical_pos == "adj":
            adj_sense_gram = str((locked_sense or {}).get("grammar") or "").lower()
            adj_gram_prof = cls.get_word_gram_profile(w_lower, pos="adj")
            if (
                "not before noun" in adj_sense_gram
                or "never before noun" in adj_sense_gram
                or bool(adj_gram_prof.get("not_before_noun"))
            ):
                is_copula_adj = True
            elif "only before noun" in adj_sense_gram or bool(adj_gram_prof.get("only_before_noun")):
                is_attributive_only_adj = True
            if not is_copula_adj and not is_attributive_only_adj and distractors:
                _ls_ex_adj = ((locked_sense.get("examples") or [None])[0] if isinstance(locked_sense, dict) else None)
                _s2_q_adj = ldoce_pattern_example or best_pattern or _ls_ex_adj or ""
                for d_cand in distractors:
                    d_clash, d_reason = cls.evaluate_syntactic_slot_clash(
                        w_lower, d_cand, anchor=anchor, anchor_type=anchor_type, pos="adj", quote=_s2_q_adj
                    )
                    if d_clash and d_reason == "adj_not_before_noun_in_attributive_slot" and anchor_type != "prep":
                        is_attributive_only_adj = True
                        break
                    if d_clash and d_reason == "adj_only_before_noun_in_predicative_slot":
                        is_copula_adj = True
                        break

        # Dictionary-first passive normalization: when a locked verb sense is marked '[often/usually/only passive]'
        # AND its primary pattern starts with 'be <VBN> ...' (e.g. 'be confined to (doing) something'),
        # promote the target to VBN before example & frame selection so the canonical passive pattern wins.
        _dict_passive_pat: Optional[str] = None
        _dict_passive_vbn: Optional[str] = None
        _dict_passive_ex: Optional[str] = None
        if (
            canonical_pos == "verb"
            and ctx.verb_form_tag in (None, "VB", "V-base")
            and isinstance(locked_sense, dict)
            and final_target.lower() == w_lower
            and not cxn_override_pat
        ):
            _v_gram = str(locked_sense.get("grammar") or "").lower()
            _ls_pats = [str(p or "").strip() for p in (locked_sense.get("patterns") or []) if p]
            if (
                any(tag in _v_gram for tag in ("often passive", "usually passive", "only passive"))
                and _ls_pats
            ):
                _vbn_cand = (cls._inflect_verb(w_lower, "VBN") or "").lower()
                if _vbn_cand and _vbn_cand != w_lower and re.match(rf"^be\s+{re.escape(_vbn_cand)}\b", _ls_pats[0], re.IGNORECASE):
                    _p_ex = next(
                        (
                            str(ex).strip()
                            for ex in (locked_sense.get("examples") or [])
                            if ex and re.search(rf"\b{re.escape(_vbn_cand)}\b", str(ex), re.IGNORECASE)
                        ),
                        None,
                    )
                    if _p_ex:
                        _dict_passive_pat = _ls_pats[0]
                        _dict_passive_vbn = _vbn_cand
                        _dict_passive_ex = _p_ex
                        best_pattern = _dict_passive_pat
                        if anchor_type == "object":
                            anchor = None
                            anchor_type = None

        # 5.3 Five-Source Optimal Example Pre-Selection (GEMINI.md §3.2):
        # Evaluate pure 5 LDOCE compartments (grammar_boxes, pattern_bundles & sense_examples,
        # LDOCE Thesaurus, Language Activator, curated Collocations/cross_collocations) to select
        # the single best, sense-isolated, complete authentic sentence before deriving cloze_slot_frame.
        # (Oxford Thesaurus and raw BNC fragments permanently excluded).
        winning_example_source = "none"
        _raw_q = (it.get("quote") or it.get("raw_quote") or "").strip()
        opt_ex = None
        _shell_noun_anchors = ("shell_to_do", "shell_of_doing", "shell_that")
        _verb_cxn_anchors = ("sb_to_do", "to_inf", "gerund")
        if not causative_extraposition_pat and (
            (not cxn_override_pat and anchor_type not in _cxn_anchor_types)
            or (canonical_pos == "noun" and anchor_type in _shell_noun_anchors)
            or (canonical_pos == "verb" and anchor_type in _verb_cxn_anchors)
        ):
            opt_ex, opt_pat, winning_example_source = cls.select_optimal_five_source_example(
                target_entry=target_entry,
                locked_sense=locked_sense,
                t_s_idx=t_s_idx,
                final_target=_dict_passive_vbn or final_target,
                base_word=str((target_entry or {}).get("word") or w_lower).strip().lower(),
                canonical_pos=canonical_pos,
                definition=skeleton_definition,
                quote=it.get("quote") or it.get("raw_quote"),
                anchor=anchor,
                anchor_type=anchor_type,
                best_pattern=best_pattern,
                current_example=ldoce_pattern_example,
                is_copula_adj=is_copula_adj,
                is_attributive_only_adj=is_attributive_only_adj,
            )
            if opt_ex:
                ldoce_pattern_example = opt_ex
            if not cxn_override_pat and anchor_type not in _cxn_anchor_types:
                if opt_pat:
                    best_pattern = opt_pat
                elif opt_ex:
                    _keep_neg_modal_pat = bool(
                        best_pattern
                        and re.match(
                            r"^(?:cannot|can't|couldn't|could not|not|never)\b",
                            str(best_pattern).strip(),
                            re.I,
                        )
                    )
                    if not _keep_neg_modal_pat:
                        best_pattern = None
            elif opt_pat and not best_pattern:
                best_pattern = opt_pat
        if _dict_passive_pat and _dict_passive_vbn:
            best_pattern = _dict_passive_pat
            if not ldoce_pattern_example or not re.search(rf"\b{re.escape(_dict_passive_vbn)}\b", ldoce_pattern_example, re.IGNORECASE):
                ldoce_pattern_example = _dict_passive_ex

        # Synchronize `modified_noun` anchor to the syntactic partner in `ldoce_pattern_example` when `anchor`
        # is absent from the winning example AND came from:
        #   (1) a generic light noun in the quote ('diplomatic move'),
        #   (2) an unattested dictionary fallback absent from the quote ('outdated' -> 'method'),
        #   (3) a non-attributive quote fallback ('analogous' -> 'sponsorship'), or
        #   (4) a sense whose winning example instantiates a bound prepositional frame ('silent on').
        if (
            canonical_pos == "adj"
            and anchor_type == "modified_noun"
            and anchor
            and ldoce_pattern_example
            and not re.search(rf"\b{re.escape(str(anchor).lower())}\w*\b", ldoce_pattern_example.lower())
        ):
            try:
                _sync_doc = nlp(ldoce_pattern_example)
                _, _, _sync_tok = cls._find_target_span_in_doc(
                    _sync_doc,
                    final_target.lower(),
                    base_str=str((target_entry or {}).get("word") or w_lower).strip().lower(),
                    t_forms=target_inflections_set,
                )
                if _sync_tok is not None:
                    _ex_partner, _ex_ptype, _ = cls._example_partner(_sync_tok, final_target, "adj")
                    if _ex_ptype == "prep" and _ex_partner not in attested_adj_preps:
                        _ex_partner, _ex_ptype = None, None
                        if _sync_tok.head and _sync_tok.head.pos_ in ("AUX", "VERB"):
                            for _ch in _sync_tok.head.children:
                                if _ch.dep_ in ("nsubj", "nsubjpass") and _ch.pos_ in ("NOUN", "PROPN"):
                                    _c_lem = (_ch.lemma_ or _ch.text).lower()
                                    if len(_c_lem) >= 3 and _c_lem not in cls._ANCHOR_STOPWORDS and _c_lem != final_target.lower():
                                        _ex_partner, _ex_ptype = _c_lem, "verb_copula"
                                        break
                    _should_sync_adj_anchor = (
                        not quote_adj_is_attributive
                        or _ex_ptype == "prep"
                        or str(anchor).strip().lower() in {"move", "thing", "one", "ones", "way", "part", "place", "time", "point", "case", "type", "kind", "sort"}
                        or not re.search(rf"\b{re.escape(str(anchor).lower())}\w*\b", str(it.get("quote") or "").lower())
                    )
                    if (
                        _should_sync_adj_anchor
                        and _ex_partner
                        and _ex_ptype in ("modified_noun", "prep", "verb_copula")
                        and not cls._in_forbidden_word_set(_ex_partner, batch_target_words)
                    ):
                        anchor = _ex_partner
                        anchor_type = _ex_ptype
                        ctx.anchor = anchor
                        ctx.anchor_type = anchor_type
                        if _ex_ptype == "prep" and not best_pattern:
                            best_pattern = f"{final_target.lower()} {_ex_partner}"
                        if any(
                            cls.double_key_collision(final_target, d, anchor=anchor, anchor_type=anchor_type, pos="adj")[0]
                            for d in dist_list
                        ):
                            distractors, dist_meta = _clear_and_refill_distractors(distractors, dist_meta)
                            distractors3 = distractors[:3]
                            raw_options = distractors3[:slot] + [slot_target] + distractors3[slot:]
                            used_distractors.update(distractors3)
                            final_options = raw_options
                            dist_list = [opt for opt in final_options if opt.lower() != final_target.lower()]
                            dist_str = ", ".join(dist_list)
            except Exception:
                pass

        # Synchronize adverb `anchor` & `anchor_type` to the syntactic partner in `ldoce_pattern_example`
        # ONLY when no anchor was determined yet! If an anchor was already resolved (e.g. from the textbook quote
        # like 'follow' for 'closely'), NEVER overwrite it with an unrelated partner from the dictionary example.
        if (
            canonical_pos == "adv"
            and anchor_type not in ("discourse", "sentence_adv", "frequency_adv")
            and not anchor
            and ldoce_pattern_example
        ):
            try:
                _sync_adv_doc = nlp(ldoce_pattern_example)
                _, _, _sync_adv_tok = cls._find_target_span_in_doc(
                    _sync_adv_doc,
                    final_target.lower(),
                    base_str=final_target.lower(),
                    t_forms={final_target.lower()},
                )
                if _sync_adv_tok is not None:
                    _adv_partner, _adv_ptype, _ = cls._example_partner(_sync_adv_tok, final_target, "adv")
                    if (
                        _adv_partner
                        and _adv_ptype in ("modifies_adj", "modifies_verb")
                        and not cls._in_forbidden_word_set(_adv_partner, batch_target_words)
                    ):
                        anchor = _adv_partner
                        anchor_type = _adv_ptype
            except Exception:
                pass

        # Deep Passive & Transitive Phrasal-Verb Object Anchor Synchronization:
        # When a verbal phrase or transitive verb has no anchor yet (or only a contextual quote fallback absent from the example)
        # and `ldoce_pattern_example` instantiates a concrete direct object (`dobj`) or passive Patient (`nsubjpass`),
        # project that Patient noun as `anchor` (`anchor_type = "object"`) so the LLM prompt locks onto the concrete Patient ('受动者').
        if (
            canonical_pos in ("verb", "phrase")
            and anchor_type not in _cxn_anchor_types
            and ldoce_pattern_example
            and (
                not anchor
                or anchor_type in ("contextual", "collocation")
                or (
                    anchor_type in ("prep", "object")
                    and not re.search(rf"\b{re.escape(str(anchor).lower())}\w*\b", ldoce_pattern_example.lower())
                )
            )
        ):
            try:
                _sync_v_doc = nlp(ldoce_pattern_example)
                _head_v_tok = None
                if " " in final_target.lower():
                    _ft_words = [t for t in re.findall(r"[a-z]+", final_target.lower()) if t not in ("sb", "sth", "somebody", "something", "one", "ones")]
                    if _ft_words:
                        _f_forms = {_ft_words[0]} | set(cls.inflected_forms(_ft_words[0]))
                        _l_w = _ft_words[-1]
                        for _tk in _sync_v_doc:
                            if (_tk.text.lower() in _f_forms or _tk.lemma_.lower() == _ft_words[0]) and _tk.pos_ in ("VERB", "AUX"):
                                if any(
                                    _sync_v_doc[_j].text.lower() == _l_w or _sync_v_doc[_j].lemma_.lower() == _l_w
                                    for _j in range(_tk.i + 1, min(len(_sync_v_doc), _tk.i + len(_ft_words) + 4))
                                ):
                                    _head_v_tok = _tk
                                    break
                else:
                    _, _, _head_v_tok = cls._find_target_span_in_doc(
                        _sync_v_doc,
                        final_target.lower(),
                        base_str=str((target_entry or {}).get("word") or w_lower).strip().lower(),
                        t_forms=target_inflections_set,
                    )
                if _head_v_tok is not None and _head_v_tok.pos_ in ("VERB", "AUX"):
                    _is_v_pass = any(c.dep_ in ("auxpass", "nsubjpass") for c in _head_v_tok.children)
                    _pat_obj_tok = next(
                        (
                            c for c in _head_v_tok.children
                            if (c.dep_ in ("dobj", "obj") or (_is_v_pass and c.dep_ == "nsubjpass"))
                            and c.pos_ == "NOUN"
                            and c.ent_type_ not in ("PERSON", "ORG", "GPE", "LOC", "FAC", "PRODUCT", "WORK_OF_ART", "EVENT", "NORP", "LAW", "LANGUAGE")
                            and c.lemma_.lower() not in cls._ANCHOR_STOPWORDS
                            and not cls._in_forbidden_word_set(c.lemma_.lower(), batch_target_words)
                        ),
                        None,
                    )
                    if _pat_obj_tok is not None:
                        anchor = _pat_obj_tok.text.lower() if _pat_obj_tok.tag_ == "NNS" else _pat_obj_tok.lemma_.lower()
                        anchor_type = "object"
            except Exception:
                pass

        # Final Atomic Pattern-Anchor-Example Synchronization (GEMINI.md §1.10):
        # Ensure best_pattern never claims a preposition that clashes with final anchor or is absent from ldoce_pattern_example.
        if best_pattern and anchor_type not in _cxn_anchor_types and not causative_extraposition_pat and not cxn_override_pat:
            p_clean_sync = re.sub(r"\[.*?\]|\(.*?\)", "", best_pattern).strip().lower()
            p_for_prep_sync = re.sub(r"\bto\s+(?:do(?:\s+something)?|\w+ing)\b", "", p_clean_sync)
            pat_preps_sync = re.findall(
                r"\b(on|in|at|for|with|about|under|from|to|by|into|of|between|over|against|towards|upon)\b",
                p_for_prep_sync
            )
            if pat_preps_sync:
                if anchor and anchor_type == "prep" and anchor.lower() not in pat_preps_sync:
                    # Re-select a sense pattern that matches the final anchor, or clear best_pattern
                    re_bundle = cls.pick_atomic_pattern_bundle(
                        locked_sense, final_target, quote=_frame_quote, preferred_anchor=anchor
                    )
                    if re_bundle and re_bundle.get("pattern") and anchor.lower() in (re_bundle.get("preps") or []):
                        re_ex = re_bundle.get("example")
                        if re_ex and (
                            cls._is_complete_finite_sentence(re_ex)
                            or not cls._is_complete_finite_sentence(ldoce_pattern_example)
                        ):
                            best_pattern = re_bundle["pattern"]
                            ldoce_pattern_example = re_ex
                        elif ldoce_pattern_example and cls._example_attests_prep_valency(
                            ldoce_pattern_example, final_target, anchor.lower(), prep_dir="any"
                        ):
                            best_pattern = re_bundle["pattern"]
                        else:
                            best_pattern = None
                    else:
                        best_pattern = None
                elif ldoce_pattern_example:
                    if canonical_pos == "noun":
                        _p_dir = "pre" if any(p_for_prep_sync.startswith(pp + " ") for pp in pat_preps_sync) else "post"
                        if not any(
                            cls._example_attests_prep_valency(ldoce_pattern_example, final_target, pp, prep_dir=_p_dir)
                            for pp in pat_preps_sync
                        ):
                            best_pattern = None
                    elif not any(re.search(rf"\b{re.escape(pp)}\b", ldoce_pattern_example.lower()) for pp in pat_preps_sync):
                        best_pattern = None

        # Derive Authentic Cloze Sentence Frame Prototype if an authentic example is available
        if ldoce_pattern_example:
            try:
                ex_doc = nlp(ldoce_pattern_example)
                ex_s_i, ex_e_i, _ = cls._find_target_span_in_doc(
                    ex_doc,
                    final_target.lower(),
                    base_str=str((target_entry or {}).get("word") or w_lower).strip().lower(),
                    t_forms=target_inflections_set,
                )
                if ex_s_i is not None and ex_e_i is not None:
                    tok_texts = (
                        [t.text for t in ex_doc[:ex_s_i]]
                        + ["____"]
                        + [t.text for t in ex_doc[ex_e_i:]]
                    )
                    ldoce_cloze_frame = " ".join(tok_texts)
            except Exception:
                ldoce_cloze_frame = None

        if anchor_type == "partitive" and anchor and ldoce_cloze_frame:
            quant_lem = (prep_obj or (anchor.split()[0] if anchor.split() else "")).lower()
            if quant_lem and not re.search(rf"\b{re.escape(quant_lem)}\w*\b", ldoce_cloze_frame.lower()):
                ldoce_cloze_frame = None


        ctx.anchor = anchor
        ctx.anchor_type = anchor_type
        ctx.best_pattern = best_pattern
        ctx.dist_list = dist_list
        ctx.dist_meta = dist_meta
        ctx.dist_str = dist_str
        ctx.distractors = distractors
        ctx.distractors3 = distractors3
        ctx.final_options = final_options
        ctx.ldoce_cloze_frame = ldoce_cloze_frame
        ctx.ldoce_pattern_example = ldoce_pattern_example
        ctx.raw_options = raw_options
        st.is_attributive_only_adj = is_attributive_only_adj
        st.is_copula_adj = is_copula_adj

    @classmethod
    def _stage2_align_inflection_and_pattern(
        cls,
        ctx: SkeletonContext,
        st: _AssemblyState,
        used_distractors: Set[str], batch_target_words: Set[str], nlp: Any,
    ) -> None:
        anchor = ctx.anchor
        anchor_downgrade = ctx.anchor_downgrade
        anchor_type = ctx.anchor_type
        best_pattern = ctx.best_pattern
        canonical_pos = ctx.canonical_pos
        correct_answer_index = ctx.correct_answer_index
        dist_list = ctx.dist_list
        dist_meta = ctx.dist_meta
        dist_str = ctx.dist_str
        distractors = ctx.distractors
        distractors3 = ctx.distractors3
        final_options = ctx.final_options
        final_target = ctx.final_target
        half_slice_target = ctx.half_slice_target
        inflection_desc = ctx.inflection_desc
        is_idiom_slot = ctx.is_idiom_slot
        is_plural_noun = ctx.is_plural_noun
        is_quantifier_frame = ctx.is_quantifier_frame
        it = ctx.it
        ldoce_cloze_frame = ctx.ldoce_cloze_frame
        ldoce_pattern_example = ctx.ldoce_pattern_example
        locked_sense = ctx.locked_sense
        quote_shown_prep = ctx.quote_shown_prep
        raw_w_item = ctx.raw_w_item
        slot = ctx.slot
        slot_target = ctx.slot_target
        verb_form_tag = ctx.verb_form_tag
        w_lower = ctx.w_lower
        _base_options = st.base_options
        _orig_inflection_desc = st.orig_inflection_desc
        _form_remap = st.form_remap
        _entry_base_word = st.entry_base_word
        _other_batch_targets = st.other_batch_targets
        bad_bases = st.bad_bases
        filtered_base_dists = st.filtered_base_dists
        is_pure_uncountable_target = st.is_pure_uncountable_target
        resolved_obj_anim = st.resolved_obj_anim

        def _clear_and_refill_distractors(
            curr_distractors: List[str],
            curr_meta: Dict[str, str],
            extra_exclude: Optional[Set[str]] = None,
        ) -> Tuple[List[str], Dict[str, str]]:
            return cls._clear_and_refill_distractors(
                ctx, curr_distractors, curr_meta, used_distractors, extra_exclude=extra_exclude
            )

        # Prescribed-Inflection Concordance 
        _base_options = list(final_options)
        _orig_inflection_desc = inflection_desc
        _reconcile_example = ldoce_pattern_example
        if (
            canonical_pos == "verb"
            and quote_shown_prep
            and _reconcile_example
            and re.search(rf"\b{re.escape(final_target.lower())}\b", (it.get("quote") or "").lower())
            and not re.search(rf"\b{re.escape(final_target.lower())}\b", _reconcile_example.lower())
        ):
            _reconcile_example = None
        inflection_desc, final_options, final_target, verb_form_tag = cls._reconcile_prescribed_inflection(
            base_options=_base_options,
            target_index=min(correct_answer_index, max(0, len(_base_options) - 1)),
            target_word=final_target,
            canonical_pos=canonical_pos,
            inflection_desc=_orig_inflection_desc,
            authentic_example=_reconcile_example,
            quote=it.get("quote") or it.get("raw_quote"),
        )
        # Tier 3A: When locked sense's primary pattern is passive `be <VBN> ...` (e.g. `be saturated (with something)`),
        # align target & options to past participle (`VBN`) so passive frames pass roundtrip cleanly.
        if canonical_pos == "verb" and verb_form_tag in (None, "VB", "V-base") and best_pattern and final_target.lower() == w_lower:
            _vbn_form = (cls._inflect_verb(w_lower, "VBN") or "").lower()
            if (
                _vbn_form
                and _vbn_form != w_lower
                and re.match(rf"^be\s+{re.escape(_vbn_form)}\b", best_pattern.strip(), re.IGNORECASE)
                and (
                    re.search(rf"\b{re.escape(_vbn_form)}\b", str(it.get("quote") or ""), re.IGNORECASE)
                    or re.search(rf"\b{re.escape(_vbn_form)}\b", str(ldoce_pattern_example or ""), re.IGNORECASE)
                )
            ):
                _vbn_opts: List[str] = []
                _vbn_ok = True
                for _bo in _base_options:
                    _bv = (cls._inflect_verb(_bo.strip().lower(), "VBN") or "").lower()
                    if not _bv:
                        _vbn_ok = False
                        break
                    _vbn_opts.append(_bv)
                if _vbn_ok and len(_vbn_opts) == len(_base_options):
                    final_options = _vbn_opts
                    final_target = _vbn_form
                    verb_form_tag = "VBN"
                    inflection_desc = "past participle"
                    _form_remap_vbn = {b: f for b, f in zip(_base_options, final_options)}
                    dist_meta = {_form_remap_vbn.get(k, k): v for k, v in dist_meta.items()}
                    dist_list = [opt for opt in final_options if opt.lower() != final_target.lower()]
        if final_options:
            correct_answer_index = next(
                (i for i, o in enumerate(final_options) if o.lower() == final_target.lower()),
                min(correct_answer_index, len(final_options) - 1),
            )
        eff_pos = "noun" if is_quantifier_frame else canonical_pos
        if ldoce_cloze_frame and anchor_type == "prep" and (
            not quote_shown_prep or canonical_pos == "adj"
        ):
            _m_fp = re.search(
                r"_{2,}\s+(to|with|from|on|for|in|into|of|against|at|upon|towards|toward|over|under|about|by|as)\b",
                ldoce_cloze_frame,
                flags=re.IGNORECASE,
            )
            if _m_fp and _m_fp.group(1).lower() != (anchor or "").lower():
                anchor = _m_fp.group(1).lower()
        if ldoce_cloze_frame and canonical_pos == "adj" and (not anchor or anchor_type == "collocation"):
            _m_fn = re.search(r"_{2,}\s+([a-z]{3,})\b", ldoce_cloze_frame, flags=re.IGNORECASE)
            if _m_fn:
                _fn_cand = _m_fn.group(1).lower()
                if _fn_cand not in (
                    "and", "for", "with", "from", "into", "that", "this", "than",
                    "one", "ones", "way", "thing", "things", "very", "much",
                ) and cls.get_pedlex_collocations(_fn_cand):
                    anchor = _fn_cand
                    anchor_type = "modified_noun"
        _modified_noun_coll_adjs: Set[str] = set()
        if canonical_pos == "adj" and anchor_type == "modified_noun" and anchor:
            _mn_coll = cls.get_pedlex_collocations(anchor.strip().lower()) or {}
            _modified_noun_coll_adjs = {
                a.split()[0].lower() for a in _mn_coll.get("adj", []) if a
            }

        _ls_ex_dk = ((locked_sense.get("examples") or [None])[0] if isinstance(locked_sense, dict) else None)
        _s2_q_dk = ldoce_pattern_example or best_pattern or _ls_ex_dk or ""
        has_double_key_collision = (
            not half_slice_target
            and canonical_pos != "function_word"
            and any(
                opt.lower() != final_target.lower()
                and (
                    cls.double_key_collision(
                        final_target, opt, anchor, anchor_type, pos=eff_pos, quote=_s2_q_dk
                    )[0]
                    or (
                        dist_meta.get(opt) != "antonym"
                        and opt.lower() in _modified_noun_coll_adjs
                    )
                )
                for opt in final_options
            )
        )
        if has_double_key_collision:
            bad_bases = {
                b for b, f in zip(_base_options, final_options)
                if f.lower() != final_target.lower()
                and (
                    cls.double_key_collision(
                        final_target, f, anchor, anchor_type, pos=eff_pos, quote=_s2_q_dk
                    )[0]
                    or (
                        dist_meta.get(b) != "antonym"
                        and f.lower() in _modified_noun_coll_adjs
                    )
                )
            }
            filtered_base_dists = [d for d in distractors if d not in bad_bases]
            distractors, dist_meta = _clear_and_refill_distractors(filtered_base_dists, dist_meta, extra_exclude=bad_bases)
            distractors3 = distractors[:3]
            _base_options = distractors3[:slot] + [slot_target] + distractors3[slot:]
            inflection_desc, final_options, final_target, verb_form_tag = cls._reconcile_prescribed_inflection(
                base_options=_base_options,
                target_index=correct_answer_index,
                target_word=slot_target,
                canonical_pos=canonical_pos,
                inflection_desc=_orig_inflection_desc,
                authentic_example=ldoce_pattern_example,
                quote=it.get("quote") or it.get("raw_quote"),
            )
        if final_options != _base_options or has_double_key_collision:
            _form_remap = {b: f for b, f in zip(_base_options, final_options)}
            dist_meta = {_form_remap.get(k, k): v for k, v in dist_meta.items()}
            used_distractors.update(o for o in final_options if o.lower() != final_target.lower())
            dist_list = [opt for opt in final_options if opt.lower() != final_target.lower()]
            dist_str = ", ".join(dist_list)

        anchor_downgrade = None
        if not anchor and canonical_pos == "noun" and not is_idiom_slot:
            anchor_downgrade = "sense_recognition"

        if best_pattern:
            best_pattern = re.sub(
                r"\b(?:American|British|Australian|North American)\s+English\b",
                "",
                best_pattern,
                flags=re.IGNORECASE,
            )
            best_pattern = re.sub(
                r"\b(?:formal|informal|spoken|written|technical|literary|dialect)\b",
                "",
                best_pattern,
                flags=re.IGNORECASE,
            )
            # Normalize separable phrasal verb patterns (e.g. 'pack something ↔ up' -> 'pack up [sth]')
            m_sep_pv = re.match(
                r"^([a-zA-Z]+)\s+(something\s+or\s+somebody|somebody\s+or\s+something|somebody/something|something/somebody|somebody|something|sb/sth|sth/sb|sb|sth)\s*(?:↔|<->|↔)?\s*([a-zA-Z]+(?:\s+[a-zA-Z]+)*)$",
                best_pattern.strip(),
                flags=re.IGNORECASE,
            )
            if m_sep_pv and f"{m_sep_pv.group(1)} {m_sep_pv.group(3)}".lower() == w_lower:
                if verb_form_tag == "VBN":
                    best_pattern = ""
                else:
                    obj_raw = m_sep_pv.group(2).lower()
                    obj_tag = "[sb/sth]" if ("somebody" in obj_raw and "something" in obj_raw) or "/" in obj_raw else ("[sb]" if obj_raw in ("somebody", "sb") else "[sth]")
                    best_pattern = f"{final_target} {obj_tag}"
            best_pattern = re.sub(r"\s+", " ", best_pattern).strip()

        # Synthesize explicit object-slot pattern for transitive/prepositional phrasal verbs
        # (e.g. 'catch up with' -> 'catch up with [sb/sth]') when PedLex stores the object slot in phrasal_headword or raw_w_item
        if not best_pattern and canonical_pos == "phrase" and verb_form_tag != "VBN":
            pv_hw = str((locked_sense or {}).get("phrasal_headword") or "").strip()
            raw_hw_src = pv_hw if pv_hw and w_lower in pv_hw.lower() else (raw_w_item or "")
            m_trail_obj = re.search(
                rf"\b{re.escape(w_lower)}\s+(\[?(?:somebody/something|something/somebody|sb/sth|sth/sb|somebody|something|sb|sth)\]?)\b",
                raw_hw_src,
                flags=re.IGNORECASE,
            )
            if m_trail_obj:
                obj_tok = m_trail_obj.group(1).strip("[]").lower()
                if obj_tok in ("somebody/something", "something/somebody", "sb/sth", "sth/sb"):
                    obj_tag = "[sb/sth]"
                elif obj_tok in ("somebody", "sb"):
                    obj_tag = "[sb]"
                else:
                    obj_tag = "[sth]"
                best_pattern = f"{final_target} {obj_tag}"
            elif any(
                w_lower.endswith(" " + p)
                for p in ("with", "to", "for", "of", "into", "from", "on", "at", "about", "against", "upon", "over", "after")
            ):
                best_pattern = f"{final_target} [sb/sth]"

        if best_pattern and (is_plural_noun or (canonical_pos in ("verb", "phrase") and final_target.lower() != w_lower)):
            best_pattern = re.sub(r"\b" + re.escape(w_lower) + r"\b", final_target, best_pattern, flags=re.IGNORECASE)

        # Resolve slash-separated lexical alternatives and object animacy directly on best_pattern
        # (e.g. 'regulatory body/authority/agency' -> 'regulatory authority', 'wind up in/at/with etc' -> 'wind up in',
        # 'catch up with [sb/sth]' -> 'catch up with someone' or 'catch up with something' matching the example)
        # so Pattern and Fit into frame are 100% single-form and never expose raw slashes.
        # Preserve dictionary slash placeholder `[someone/something]` natively instead of guessing animacy
        # from a single example sentence (e.g. `communicate with somebody/something` -> `... ____ with [someone/something]`).
        resolved_obj_anim = "[someone/something]"
        _entry_base_word = (
            str(ctx.entry_base.get("word") or "").strip().lower()
            if isinstance(ctx.entry_base, dict)
            else str(ctx.entry_base or "").strip().lower()
        )
        _self_forms_for_gate = {
            f.lower()
            for f in (final_target, w_lower, _entry_base_word, cls.lemma_of(w_lower))
            if f
        }
        _self_tokens_for_gate = {
            tk
            for f in _self_forms_for_gate
            for tk in re.findall(r"[a-z]+", f)
        }
        _other_batch_targets = {
            fw.lower()
            for fw in (batch_target_words or set())
            if fw and fw.lower() not in _self_forms_for_gate
        }
        if best_pattern:
            best_pattern = re.sub(r"\s+\betc\.?(?=\s|$)", "", best_pattern, flags=re.IGNORECASE).strip()
            best_pattern = re.sub(
                r"\[(?:sb/sth|sth/sb|somebody/something|something/somebody)\]|\b(?:somebody/something|something/somebody|sb/sth|sth/sb)\b",
                resolved_obj_anim,
                best_pattern,
                flags=re.IGNORECASE,
            )
            if "/" in best_pattern:
                _clause_parts = [sp.strip() for sp in best_pattern.split("/") if sp.strip()]
                _bw_for_clause = (w_lower or final_target.lower()).strip()
                if (
                    len(_clause_parts) >= 2
                    and all(len(sp.split()) >= 2 for sp in _clause_parts)
                    and _bw_for_clause
                    and all(re.search(rf"\b{re.escape(_bw_for_clause)}\b", sp.lower()) for sp in _clause_parts)
                ):
                    best_pattern = _clause_parts[0]
            if "/" in best_pattern:
                ex_low_for_slash = (ldoce_pattern_example or "").lower()
                anc_low_for_slash = str(anchor or "").strip().lower()
                # Resolve multi-word preposition slash alternatives (`into/out of`, `in/from/out of`) before single-word slash splitting
                def _pick_multiword_prep_slash(m: re.Match) -> str:
                    mw_alts = [p.strip() for p in m.group(1).split("/") if p.strip()] + ["out of"]
                    if anc_low_for_slash and anc_low_for_slash in [a.lower() for a in mw_alts]:
                        return next(a for a in mw_alts if a.lower() == anc_low_for_slash)
                    if ex_low_for_slash:
                        for alt in mw_alts:
                            if re.search(rf"\b{re.escape(alt.lower())}\b", ex_low_for_slash):
                                return alt
                    _def_low_for_slash = str((locked_sense or {}).get("definition") or "").lower()
                    if _def_low_for_slash:
                        for alt in mw_alts:
                            if re.search(rf"\b{re.escape(alt.lower())}\b", _def_low_for_slash):
                                return alt
                    return mw_alts[0]
                best_pattern = re.sub(r"\b([a-z]+(?:/[a-z]+)*)/out\s+of\b", _pick_multiword_prep_slash, best_pattern, flags=re.IGNORECASE)
                def _pick_slash_alt(m: re.Match) -> str:
                    alts = [a for a in m.group(0).split("/") if a]
                    if set(a.lower() for a in alts) <= {"sb", "sth", "somebody", "something", "someone"}:
                        return resolved_obj_anim
                    safe_alts = [
                        a for a in alts
                        if a.lower() in cls._COMMON_GRAMMAR_WORDS
                        or not cls._in_forbidden_word_set(a.lower(), _other_batch_targets)
                    ]
                    pool = safe_alts or alts
                    if anc_low_for_slash and anc_low_for_slash in [a.lower() for a in pool]:
                        return next(a for a in pool if a.lower() == anc_low_for_slash)
                    for a in pool:
                        if ex_low_for_slash and re.search(rf"\b{re.escape(a.lower())}\w*\b", ex_low_for_slash):
                            return a
                    return pool[0]
                best_pattern = re.sub(
                    r"(?<!\[)\b[a-zA-Z]+(?:/[a-zA-Z]+)+\b(?!\])",
                    _pick_slash_alt,
                    best_pattern,
                ).strip()
            if "one's" in w_lower.split():
                best_pattern = re.sub(
                    r"\b(?:somebody's|someone's|sb's|your)\b",
                    "one's",
                    best_pattern,
                    flags=re.IGNORECASE,
                )
                if final_target.lower() != w_lower:
                    best_pattern = re.sub(
                        r"\b" + re.escape(w_lower) + r"\b",
                        final_target,
                        best_pattern,
                        flags=re.IGNORECASE,
                    )

        # Compute noun countability and option initial flags before finalizing `cloze_slot_frame`
        t_noun_gram_str = str((locked_sense or {}).get("grammar") or "").lower() if canonical_pos == "noun" else ""
        t_noun_gram_prof = cls.get_word_gram_profile(w_lower, pos="noun") if canonical_pos == "noun" else {}
        is_pure_uncountable_target = (
            canonical_pos == "noun"
            and not is_plural_noun
            and (
                bool(t_noun_gram_prof.get("pure_uncountable"))
                or (
                    "uncountable" in t_noun_gram_str
                    and not re.search(r"\bcountable\b", t_noun_gram_str)
                    and not re.search(r"\bplural\b", t_noun_gram_str)
                )
            )
        )
        is_target_strictly_countable = (
            canonical_pos == "noun"
            and not is_pure_uncountable_target
            and (
                is_plural_noun
                or (
                    "uncountable" not in t_noun_gram_str
                    and (
                        bool(re.search(r"\bcountable\b", t_noun_gram_str))
                        or bool(t_noun_gram_prof.get("pure_countable"))
                    )
                )
            )
        )
        has_uncountable_contrast_foil = (
            is_target_strictly_countable
            and any(
                dist_meta.get(o) == "countability_contrast_uncountable"
                or dist_meta.get(o.lower()) == "countability_contrast_uncountable"
                or o.lower() in set(cls._NOUN_COUNTABILITY_CONTRAST_MAP.get(w_lower, []))
                or (is_plural_noun and cls.get_word_gram_profile(o.lower(), pos="noun").get("pure_uncountable"))
                for o in dist_list
            )
        )
        has_mixed_vc_initials = (
            canonical_pos in ("noun", "adj")
            and bool(final_options)
            and any(str(o).strip()[:1].lower() in "aeiou" for o in final_options if str(o).strip())
            and any(str(o).strip()[:1].lower().isalpha() and str(o).strip()[:1].lower() not in "aeiou" for o in final_options if str(o).strip())
        )


        ctx.anchor = anchor
        ctx.anchor_downgrade = anchor_downgrade
        ctx.anchor_type = anchor_type
        ctx.best_pattern = best_pattern
        ctx.correct_answer_index = correct_answer_index
        ctx.dist_list = dist_list
        ctx.dist_meta = dist_meta
        ctx.dist_str = dist_str
        ctx.distractors = distractors
        ctx.distractors3 = distractors3
        ctx.final_options = final_options
        ctx.final_target = final_target
        ctx.inflection_desc = inflection_desc
        ctx.verb_form_tag = verb_form_tag
        st.base_options = _base_options
        st.orig_inflection_desc = _orig_inflection_desc
        st.form_remap = _form_remap
        st.entry_base_word = _entry_base_word
        st.other_batch_targets = _other_batch_targets
        st.self_tokens_for_gate = _self_tokens_for_gate
        st.bad_bases = bad_bases
        st.filtered_base_dists = filtered_base_dists
        st.has_mixed_vc_initials = has_mixed_vc_initials
        st.has_uncountable_contrast_foil = has_uncountable_contrast_foil
        st.is_pure_uncountable_target = is_pure_uncountable_target
        st.resolved_obj_anim = resolved_obj_anim

    @classmethod
    def _stage3_build_slot_frame_and_stem(
        cls,
        ctx: SkeletonContext,
        st: _AssemblyState,
        used_distractors: Set[str], nlp: Any,
    ) -> None:
        anchor = ctx.anchor
        anchor_downgrade = ctx.anchor_downgrade
        anchor_type = ctx.anchor_type
        best_pattern = ctx.best_pattern
        canonical_pos = ctx.canonical_pos
        causative_extraposition_pat = ctx.causative_extraposition_pat
        correct_answer_index = ctx.correct_answer_index
        cxn_override_frame = ctx.cxn_override_frame
        cxn_override_pat = ctx.cxn_override_pat
        dist_list = ctx.dist_list
        dist_meta = ctx.dist_meta
        distractors = ctx.distractors
        distractors3 = ctx.distractors3
        final_options = ctx.final_options
        final_target = ctx.final_target
        half_slice_frame = ctx.half_slice_frame
        half_slice_target = ctx.half_slice_target
        inflection_desc = ctx.inflection_desc
        is_pedlex_plural = ctx.is_pedlex_plural
        is_plural_noun = ctx.is_plural_noun
        is_quantifier_frame = ctx.is_quantifier_frame
        it = ctx.it
        ldoce_pattern_example = ctx.ldoce_pattern_example
        locked_sense = ctx.locked_sense
        orig_disc_prep = ctx.orig_disc_prep
        quant_head_noun = ctx.quant_head_noun
        raw_pos = ctx.raw_pos
        skeleton_definition = ctx.skeleton_definition
        slot = ctx.slot
        slot_target = ctx.slot_target
        target_entry = ctx.target_entry
        verb_form_tag = ctx.verb_form_tag
        w_lower = ctx.w_lower
        _cxn_anchor_types = CXN_ANCHOR_TYPES
        is_attributive_only_adj = st.is_attributive_only_adj
        is_copula_adj = st.is_copula_adj
        _base_options = st.base_options
        _orig_inflection_desc = st.orig_inflection_desc
        _form_remap = st.form_remap
        _entry_base_word = st.entry_base_word
        _other_batch_targets = st.other_batch_targets
        _self_tokens_for_gate = st.self_tokens_for_gate
        bad_bases = st.bad_bases
        filtered_base_dists = st.filtered_base_dists
        has_mixed_vc_initials = st.has_mixed_vc_initials
        has_uncountable_contrast_foil = st.has_uncountable_contrast_foil
        is_pure_uncountable_target = st.is_pure_uncountable_target
        resolved_obj_anim = st.resolved_obj_anim
        cloze_slot_frame = st.cloze_slot_frame
        is_bound_phrase_slot = st.is_bound_phrase_slot
        task_parts = st.task_parts

        def _clear_and_refill_distractors(
            curr_distractors: List[str],
            curr_meta: Dict[str, str],
            extra_exclude: Optional[Set[str]] = None,
        ) -> Tuple[List[str], Dict[str, str]]:
            return cls._clear_and_refill_distractors(
                ctx, curr_distractors, curr_meta, used_distractors, extra_exclude=extra_exclude
            )

        # 5.4 Direct Example-to-Slot-Frame Slicing & Context-Rich Frame Synthesis
        _v_sense_gram = str((locked_sense or {}).get("grammar") or "").lower() if canonical_pos == "verb" else ""
        _is_strictly_intransitive_sense = (
            canonical_pos == "verb"
            and bool(re.search(r"\bintransitive\b", _v_sense_gram))
            and not re.search(r"\btransitive\b", _v_sense_gram)
        )
        if _is_strictly_intransitive_sense:
            if anchor_type == "object":
                _PREP_SET = {
                    "in", "on", "at", "to", "of", "for", "with", "from", "into",
                    "by", "about", "as", "around", "over", "under", "through",
                    "across", "along", "out", "up", "down",
                }
                if anchor and str(anchor).strip().lower() in _PREP_SET:
                    anchor_type = "prep"
                else:
                    anchor, anchor_type = None, "collocation"
        _is_cxn_family = bool(
            cxn_override_frame
            or causative_extraposition_pat
            or cxn_override_pat
            or anchor_type in _cxn_anchor_types
        )
        cloze_slot_frame = None
        if is_quantifier_frame and quant_head_noun:
            q_det = w_lower.split()[0] if w_lower.split() and w_lower.split()[0] in ("a", "an") else "a"
            cloze_slot_frame = f"... {q_det} ____ of"
        elif half_slice_frame:
            cloze_slot_frame = half_slice_frame
        elif cxn_override_frame:
            cloze_slot_frame = cxn_override_frame
        elif best_pattern and canonical_pos != "function_word":
            pattern_projected_frame = cls._project_dictionary_pattern_to_frame(
                raw_pattern=best_pattern,
                final_target=final_target,
                base_word=w_lower,
                canonical_pos=canonical_pos,
                verb_form_tag=verb_form_tag,
                is_plural_noun=is_plural_noun,
                is_cxn_family=_is_cxn_family,
                resolved_obj_anim=resolved_obj_anim,
                nlp=nlp,
            )
            if pattern_projected_frame:
                _vbn_has_copula_in_ex = bool(
                    canonical_pos == "verb"
                    and verb_form_tag == "VBN"
                    and re.match(r"^\.\.\.\s*_{2,}\b", pattern_projected_frame.strip())
                    and ldoce_pattern_example
                    and re.search(
                        rf"\b(?:is|are|was|were|be|been|feel|feels|felt|seem|seems|seemed|remain|remains|remained|get|gets|got)\s+{re.escape(final_target)}\b",
                        ldoce_pattern_example,
                        re.IGNORECASE,
                    )
                )
                _vbg_has_governor_in_ex = bool(
                    canonical_pos == "verb"
                    and verb_form_tag == "VBG"
                    and re.match(r"^\.\.\.\s*_{2,}\b", pattern_projected_frame.strip())
                    and ldoce_pattern_example
                    and re.search(
                        rf"\b(?:keep|keeps|kept|stop|stops|stopped|avoid|avoids|avoided|enjoy|enjoys|enjoyed|finish|finishes|finished|continue|continues|continued|is|are|was|were|be|been|by|without|after|before|in|on|of|for|from|at|about)\s+{re.escape(final_target)}\b",
                        ldoce_pattern_example,
                        re.IGNORECASE,
                    )
                )
                _is_structural_pat = bool(
                    canonical_pos == "verb"
                    and (
                        re.search(
                            r"\[(?:someone|something|someone's|something/someone|someone/something|sb|sth|doing something|doing sth)\]|to do \[sth\]|\b(?:oneself|myself|yourself|himself|herself|itself|ourselves|themselves)\b",
                            pattern_projected_frame,
                            re.I,
                        )
                        or re.search(
                            r"_{2,}\s+(?:to|with|from|on|for|in|into|of|against|at|upon|towards|toward|over|under|about|by|as)\b",
                            pattern_projected_frame,
                            re.I,
                        )
                    )
                )
                if _is_structural_pat or (not _vbn_has_copula_in_ex and not _vbg_has_governor_in_ex):
                    cloze_slot_frame = pattern_projected_frame
            elif _is_cxn_family or ("..." not in best_pattern and "…" not in best_pattern):
                # Fallback for prepositional patterns where target headword is omitted (e.g. 'on behalf of')
                p_clean = re.sub(r"\([^)]*\)", "", best_pattern).strip()
                _p_low = p_clean.lower()
                _ft_low = final_target.lower()
                _self_leaks = (
                    _p_low == _ft_low
                    or _p_low == w_lower
                    or bool(re.search(rf"\b{re.escape(_ft_low)}\b", _p_low))
                    or bool(re.search(rf"\b{re.escape(w_lower)}\b", _p_low))
                )
                if not _self_leaks and any(_p_low.startswith(prep) for prep in ("on ", "in ", "at ", "for ", "with ", "about ", "under ", "from ", "to ", "by ")):
                    cloze_slot_frame = f"... {p_clean} ____"
                elif (
                    not any(final_target.lower().endswith(" " + prep) for prep in ("on", "in", "at", "for", "with", "about", "under", "from", "to", "by", "of", "into"))
                    and any(p_clean.lower().endswith(" " + prep) for prep in ("on", "in", "at", "for", "with", "about", "under", "from", "to", "by", "of", "into"))
                ):
                    m_end_prep = re.search(r"\b(on|in|at|for|with|about|under|from|to|by|of|into)$", p_clean.lower())
                    if m_end_prep:
                        cloze_slot_frame = f"... ____ {m_end_prep.group(1)}"

        if cloze_slot_frame and len(re.findall(r"_{2,}", cloze_slot_frame)) > 1:
            cloze_slot_frame = None
        if canonical_pos == "noun" and anchor and anchor_type == "prep" and ldoce_pattern_example:
            _anc_in_ex = cls._example_attests_prep_valency(
                ldoce_pattern_example, final_target, str(anchor).strip().lower(), prep_dir="any"
            )
        else:
            _anc_in_ex = bool(
                anchor
                and (
                    not ldoce_pattern_example
                    or re.search(rf"\b{re.escape(str(anchor).strip().lower())}\b", str(ldoce_pattern_example).lower())
                )
            )
        if not cloze_slot_frame and anchor and anchor_type == "prep" and canonical_pos in ("verb", "adj") and _anc_in_ex:
            if orig_disc_prep and canonical_pos == "verb":
                cloze_slot_frame = f"... ____ {resolved_obj_anim} {anchor}"
                if not best_pattern:
                    best_pattern = f"{final_target} {resolved_obj_anim} {anchor}"
            else:
                cloze_slot_frame = f"... ____ {anchor}"
                if not best_pattern:
                    best_pattern = f"{final_target} {anchor}"

        _is_bare_det_frame = bool(
            cloze_slot_frame
            and re.match(
                r"^\.\.\.\s*(?:a|an|the|each|every|his|her|their|its|our|my|your)?\s*_{2,}\s*$",
                cloze_slot_frame.strip(),
                re.IGNORECASE,
            )
        )
        _tier1_valency_anchors = {
            "partitive", "discourse", "prep", "sb_to_do", "to_inf",
            "gerund", "that_clause", "it_extrapos", "verb_subject",
        }
        _cur_frame_str = (cloze_slot_frame or "").strip()
        _is_open_verb_placeholder = bool(
            canonical_pos == "verb"
            and re.match(
                r"^\.\.\.\s*(?:to\s+)?_{2,}\s+\[(?:something|sb/sth|something/someone|someone/something)\]\s*$",
                _cur_frame_str,
                re.IGNORECASE,
            )
        )
        _is_left_prep_noun_frame = bool(
            canonical_pos == "noun"
            and re.match(
                r"^\.\.\.\s*(?:over|by|on|in|at|through|via|under|with|for|from|to)\s+"
                r"(?:a|an|a\(n\)|the|his|her|their|its|our|my|your)?\s*_{2,}\s*$",
                _cur_frame_str,
                re.IGNORECASE,
            )
        )
        _eligible_for_tier2_frag = (
            not _is_cxn_family
            and not is_quantifier_frame
            and not half_slice_frame
            and not cxn_override_frame
            and canonical_pos in ("adj", "noun", "verb", "adv")
            and (
                anchor_type not in _tier1_valency_anchors
                or _is_left_prep_noun_frame
                or (not _cur_frame_str and not best_pattern and anchor_type not in ("partitive", "discourse"))
            )
            and (not _cur_frame_str or _is_bare_det_frame or _is_open_verb_placeholder or _is_left_prep_noun_frame)
            and not (canonical_pos == "verb" and cls.is_npi_polarity_sense(locked_sense))
        )
        _tier2_frag_frame = None
        if _eligible_for_tier2_frag:
            _tier2_frag_frame = cls._project_sense_minimal_slot(
                locked_sense=locked_sense,
                final_target=final_target,
                base_word=w_lower,
                canonical_pos=canonical_pos,
                distractors=dist_list,
                is_plural_noun=is_plural_noun,
                is_pure_uncountable=is_pure_uncountable_target,
                has_mixed_vc_initials=has_mixed_vc_initials,
                is_attributive_only_adj=is_attributive_only_adj,
                best_pattern=best_pattern,
                only_example_fragments=False,
                allow_left_prep_fallback=not _is_left_prep_noun_frame,
            )
            if _tier2_frag_frame and (
                not has_uncountable_contrast_foil
                or re.search(r"\b(?:a\(n\)|a|an)\s+_{2,}", _tier2_frag_frame, re.IGNORECASE)
            ):
                cloze_slot_frame = _tier2_frag_frame

        if cloze_slot_frame and re.search(r"\bto\s+do\s+\[?sth\]?", cloze_slot_frame, re.I):
            cloze_slot_frame = re.sub(r"\bto\s+do\s+\[?sth\]?", "to [verb]", cloze_slot_frame, flags=re.I)
        if canonical_pos == "verb" and cloze_slot_frame and re.search(r"_{2,}\s+\[someone\]\s+to\s+[a-z]+\s*$", cloze_slot_frame, re.I):
            cloze_slot_frame = re.sub(r"(_{2,}\s+\[someone\]\s+to\s+)[a-z]+\s*$", r"\1[verb]", cloze_slot_frame, flags=re.I)

        _is_npi_sense = canonical_pos == "verb" and cls.is_npi_polarity_sense(locked_sense)

        if cloze_slot_frame and not half_slice_frame and not cxn_override_frame and _other_batch_targets:
            _frame_toks = re.findall(
                r"[a-z]+",
                re.sub(r"\[[^\]]*\]", " ", cloze_slot_frame.lower()),
            )
            if any(
                len(_ft) > 2
                and _ft not in _self_tokens_for_gate
                and _ft not in cls._COMMON_GRAMMAR_WORDS
                and cls._in_forbidden_word_set(_ft, _other_batch_targets)
                for _ft in _frame_toks
            ):
                cloze_slot_frame = None

        _is_generic_obj_frame = bool(
            cloze_slot_frame
            and re.match(
                r"^\.\.\.\s*_{2,}\s+\[?(?:something|someone|sb|sth|sb/sth)\]?\s*$",
                cloze_slot_frame.strip(),
                re.I,
            )
        )
        if (not cloze_slot_frame or _is_generic_obj_frame) and isinstance(locked_sense, dict):
            _su_prefixes = [
                p for p in dict.fromkeys([
                    w_lower,
                    _entry_base_word,
                    str(cls.lemma_of(w_lower) or "").strip().lower(),
                ]) if p
            ]
            _sense_units = list(locked_sense.get("units") or []) + list(locked_sense.get("patterns") or [])
            for _su in _sense_units:
                _su_clean = re.sub(r"\([^)]*\)", "", str(_su or "")).strip()
                if "/" not in _su_clean:
                    continue
                _su_prefix = next((p for p in _su_prefixes if _su_clean.lower().startswith(f"{p} ")), None)
                if not _su_prefix:
                    continue
                _su_tail = re.sub(r"\s+\betc\.?$", "", _su_clean[len(_su_prefix) :].strip(), flags=re.I).strip()
                for _alt in _su_tail.split("/"):
                    _alt_clean = _alt.strip().lower()
                    if not _alt_clean:
                        continue
                    _alt_toks = re.findall(r"[a-z]+", _alt_clean)
                    if not _alt_toks or any(
                        len(tk) > 2
                        and tk not in _self_tokens_for_gate
                        and tk not in cls._COMMON_GRAMMAR_WORDS
                        and cls._in_forbidden_word_set(tk, _other_batch_targets)
                        for tk in _alt_toks
                    ):
                        continue
                    _cand_su = f"... ____ {_alt_clean}"
                    if cls.validate_cloze_slot_frame_roundtrip(_cand_su, final_target, canonical_pos)[0]:
                        cloze_slot_frame = _cand_su
                        break
                if cloze_slot_frame:
                    break

        # Semi-open paired-slot frame projection for LDOCE `V something/someone <prep> something/someone`
        # patterns (e.g. `sacrifice something for something` -> `... to ____ [something] for [something]`,
        # `replace something with something` -> `... ____ [something] with [something]`), freeing the LLM
        # from narrow corpus nouns (e.g. `defence`) while keeping the diagnostic preposition constraint.
        if (
            canonical_pos == "verb"
            and verb_form_tag != "VBN"
            and not cxn_override_frame
            and not half_slice_frame
            and best_pattern
        ):
            _p_pair_clean = re.sub(
                r"\(\s*doing\s*\)\s+(?:something|\[sth\]|sth)\b",
                "[(doing) something]",
                str(best_pattern),
                flags=re.IGNORECASE,
            )
            _p_pair_clean = re.sub(r"\((?!doing\))[^)]*\)", "", _p_pair_clean).strip()
            _m_pair = re.match(
                r"^(?:to\s+)?[a-z]+(?:-[a-z]+)*\s+"
                r"(something|somebody|someone|sth|sb|\[something\]|\[someone\]|\[sb/sth\]|\[sb\]|\[sth\])\s+"
                r"(for|with|from|into|to|against|by|in|on|of|over|as)\s+"
                r"(\[\(doing\)\s+something\]|something|somebody|someone|sth|sb|\[something\]|\[someone\]|\[sb/sth\]|\[sb\]|\[sth\])(?=\s|$)",
                _p_pair_clean,
                re.IGNORECASE,
            )
            if _m_pair:
                def _norm_paired_slot(raw_s: str) -> str:
                    s_low = raw_s.strip().lower()
                    if s_low == "[(doing) something]":
                        return "[(doing) something]"
                    if s_low in ("somebody", "someone", "sb", "[someone]", "[sb]"):
                        return "[someone]"
                    return "[something]"

                _slot1 = _norm_paired_slot(_m_pair.group(1))
                _prep_p = _m_pair.group(2).lower()
                _slot2 = _norm_paired_slot(_m_pair.group(3))
                _to_pref = (
                    "to "
                    if (
                        verb_form_tag in (None, "VB")
                        and cloze_slot_frame
                        and re.match(r"^\.\.\.\s*to\s+_{2,}\b", cloze_slot_frame.strip(), re.IGNORECASE)
                    )
                    else ""
                )
                cloze_slot_frame = f"... {_to_pref}____ {_slot1} {_prep_p} {_slot2}"

        # Preserve bound preposition `anchor` when noun example-slicing degraded to a bare determiner frame
        if (
            canonical_pos == "noun"
            and anchor
            and anchor_type == "prep"
            and cloze_slot_frame
            and re.match(
                r"^\.\.\.\s*(?:a\(n\)|a|an|the|his|her|their|its|our|my|your)\s+_{2,}\s*$",
                cloze_slot_frame.strip(),
                re.IGNORECASE,
            )
            and not re.search(rf"\b{re.escape(str(anchor).lower())}\b", cloze_slot_frame.lower())
        ):
            if cls.is_attested_phrase_slot(f"{anchor} ____", w_lower):
                cloze_slot_frame = f"... {anchor} ____"
            else:
                cloze_slot_frame = f"{cloze_slot_frame.strip()} {anchor}"

        # Explicit syntactic anchors only when no OALD pattern / fragment / collocation matched;
        # otherwise leave `cloze_slot_frame = None` so single words cleanly use Free LLM + Sense Guard.
        if not cloze_slot_frame:
            if canonical_pos == "adj":
                if anchor and anchor_type == "prep" and _anc_in_ex:
                    cloze_slot_frame = f"... ____ {anchor}"
            elif canonical_pos == "verb":
                if anchor and anchor_type == "prep" and _anc_in_ex:
                    cloze_slot_frame = f"... ____ {anchor}"
            elif canonical_pos == "noun":
                if anchor and anchor_type == "prep":
                    anc_low = str(anchor).strip().lower()
                    if cls.is_attested_phrase_slot(f"{anc_low} ____", w_lower):
                        cloze_slot_frame = f"... {anc_low} ____"
                    else:
                        # Only synthesize `... the ____ <prep>` when the preposition is explicitly attested
                        # as a bound noun pattern/collocation in the locked sense (never from incidental locatives like `voices in the next room`).
                        _sense_pats = [str(p or "").lower() for p in ((locked_sense or {}).get("patterns") or [])]
                        _sense_prep_cols = [
                            str(p or "").lower()
                            for p in (((locked_sense or {}).get("collocations") or {}).get("preposition") or [])
                        ] if isinstance((locked_sense or {}).get("collocations"), dict) else []
                        _bound_noun_prep = any(
                            re.search(
                                rf"\b(?:{re.escape(w_lower)}|{re.escape(final_target.lower())})\b[^.;?!]*\b{re.escape(anc_low)}\b",
                                s_item,
                            )
                            for s_item in (_sense_pats + _sense_prep_cols)
                        )
                        if _bound_noun_prep:
                            cloze_slot_frame = f"... ____ {anc_low}"
                elif anchor and anchor_type == "partitive":
                    cloze_slot_frame = f"... {anchor} ____"
                elif has_uncountable_contrast_foil and not is_plural_noun:
                    cloze_slot_frame = "... a(n) ____"
            elif canonical_pos == "adv":
                if anchor_type == "discourse":
                    cloze_slot_frame = "____, ..."
                elif anchor_type == "sentence_adv":
                    cloze_slot_frame = "... will ____ [verb phrase]"
                elif anchor_type == "frequency_adv":
                    cloze_slot_frame = "... ____ [verb phrase]"
            elif canonical_pos == "function_word":
                _fw_idx = cls._get_function_word_index()
                _fw_fam, _fw_stype = (_fw_idx.get(w_lower) or [("", "")])[0]
                if w_lower == "albeit":
                    cloze_slot_frame = "... ____ [adjective/phrase]"
                elif anchor_type == "discourse" or _fw_stype == "adverbial":
                    cloze_slot_frame = "____, ..."
                elif _fw_stype == "clausal" or (not _fw_stype and raw_pos in ("conj", "conjunction")):
                    cloze_slot_frame = "... ____ [clause]"
                elif w_lower in (
                    "despite", "in spite of", "regardless of", "notwithstanding",
                    "unlike", "regarding", "concerning", "amid", "against", "about",
                    "except", "besides", "versus", "considering", "involving",
                    "including", "excluding",
                ):
                    cloze_slot_frame = "... ____ [noun phrase]"
                else:
                    _fw_def = str(it.get("definition") or "").lower()
                    _fw_ex = str(ldoce_pattern_example or "").lower()
                    if _fw_fam == "time" or re.search(r"\b(?:period of time|time|hours?|days?|weeks?|months?|years?|minutes?|seconds?|deadline|before|during|until)\b", f"{_fw_def} {_fw_ex}"):
                        cloze_slot_frame = "... ____ [time period]"
                    elif _fw_fam == "scope" or w_lower in ("beyond", "beneath", "above", "below", "behind", "beside", "between", "via", "across", "along", "among", "toward", "towards") or re.search(r"\b(?:distance|place|area|city|town|country|building|road|street|side|river)\b", f"{_fw_def} {_fw_ex}"):
                        cloze_slot_frame = "... ____ [place]"
                    else:
                        cloze_slot_frame = "... ____ [noun phrase]"
            elif canonical_pos == "phrase":
                _p_words_fb = [t for t in re.findall(r"[a-z]+", final_target.lower()) if t]
                _TRAILING_PREPS_FB = {
                    "on", "in", "at", "for", "with", "to", "of", "from", "into", "about",
                    "by", "over", "under", "through", "up", "down", "out", "off", "away",
                    "back", "after", "against",
                }
                if len(_p_words_fb) >= 2 and _p_words_fb[-1] not in _TRAILING_PREPS_FB:
                    cloze_slot_frame = "... ____"
                else:
                    cloze_slot_frame = f"... ____ {resolved_obj_anim}"
            else:
                cloze_slot_frame = f"... ____ {resolved_obj_anim}"

        _frame_has_copula = bool(
            cloze_slot_frame
            and re.search(
                r"\b(?:be|am|is|are|was|were|been|being|become|became|fall|fell|fallen|remain|remained|stay|stayed|seem|seemed|appear|appeared|look|looked|sound|sounded|feel|felt|get|got|turn|turned|grow|grew|keep|kept)\s+(?:[a-z]+\s+)?_{2,}",
                cloze_slot_frame.lower(),
            )
        )
        _frame_has_post_prep = bool(
            cloze_slot_frame
            and re.search(
                r"_{2,}\s+(?:to|in|of|with|for|from|at|on|about|into|by|as|towards?|against)\b",
                cloze_slot_frame.lower(),
            )
        )
        if canonical_pos == "adj" and (_frame_has_copula or _frame_has_post_prep):
            is_copula_adj = True
            is_attributive_only_adj = False
        elif not is_copula_adj and not is_attributive_only_adj and canonical_pos == "adj" and (cloze_slot_frame or anchor):
            copula_lemmas = {"be", "become", "fall", "remain", "stay", "seem", "appear", "look", "sound", "smell", "taste", "feel", "get", "turn", "grow", "keep"}
            check_tokens = re.findall(r"\b[a-zA-Z]+\b", (cloze_slot_frame or "") + " " + str(anchor or ""))
            for t in check_tokens:
                doc_t = nlp(t)
                if any(tok.lemma_.lower() in copula_lemmas for tok in doc_t):
                    is_copula_adj = True
                    break

        if best_pattern and not cloze_slot_frame:
            w_lemma = nlp(w_lower)[0].lemma_.lower() if nlp else w_lower
            target_forms = set(cls.inflected_forms(w_lower)) | {w_lower, final_target, w_lemma}
            if not any(re.search(rf"\b{re.escape(f)}\b", best_pattern, re.IGNORECASE) for f in target_forms if f):
                best_pattern = None

        is_be_led_phrase = (
            canonical_pos == "phrase"
            and (inflection_desc or "base form") == "base form"
            and bool(final_target.split())
            and final_target.split()[0].lower() == "be"
        )
        _ft_words = final_target.lower().split()
        _ft_head_ent = cls.get_ldoce_entry(_ft_words[0]) if _ft_words else None
        _ft_head_pos = str((_ft_head_ent or {}).get("pos") or "").strip().lower()
        _ft_is_non_verbal_idiom = (
            (len(_ft_words) == 3 and _ft_words[1] in ("and", "or", "by", "to") and (_ft_words[0] == _ft_words[2] or _ft_words[0] in ("back", "up", "down", "in", "out", "on", "off", "more", "sooner", "now", "first", "day", "time", "side", "face", "hand", "step", "word", "pros", "ups", "odds", "ins")))
            or (len(_ft_words) >= 3 and _ft_words[1] == "of")
            or _ft_head_pos in ("noun", "adjective", "adverb", "preposition", "determiner")
        )
        _frame_has_vbn_aux = bool(
            cloze_slot_frame
            and re.search(
                r"\b(?:is|are|was|were|was/were|is/are|been|has|have|had|be|get|got|getting|feel|feels|felt|seem|seems|seemed|remain|remains|remained)\s+(?:[a-z]+\s+)?_{2,}",
                cloze_slot_frame.lower(),
            )
        )
        # Pre-inflected verb headwords (e.g. 'condensed' from an extraction heading) may enter
        # with verb_form_tag=None; infer their surface tag so they never emit a 'Base-form verb slot' hint.
        if canonical_pos == "verb" and verb_form_tag in (None, "VB") and " " not in final_target:
            _ft_low = final_target.strip().lower()
            _ft_lem = (
                cls._surface_lemma(_ft_low)
                if hasattr(cls, "_surface_lemma")
                else cls.lemma_of(_ft_low)
            ) or _ft_low
            if _ft_low and _ft_low != _ft_lem:
                if _ft_low.endswith("ing"):
                    verb_form_tag = "VBG"
                    inflection_desc = "present participle"
                elif _ft_low.endswith("ed"):
                    verb_form_tag = "VBN" if _frame_has_vbn_aux else "VBD"
                    inflection_desc = "past participle" if _frame_has_vbn_aux else "past tense"
                elif _ft_low.endswith("s"):
                    verb_form_tag = "VBZ"
                    inflection_desc = "3rd-person singular"
                else:
                    verb_form_tag = "VBN" if _frame_has_vbn_aux else "VBD"
                    inflection_desc = "past participle" if _frame_has_vbn_aux else "past tense"
        is_base_verb_slot = (
            (inflection_desc or "base form") == "base form"
            and verb_form_tag in (None, "VB")
            and not is_plural_noun
            and not is_be_led_phrase
            and not _frame_has_vbn_aux
            and (
                canonical_pos == "verb"
                or (
                    canonical_pos == "phrase"
                    and str((target_entry or {}).get("pos", "")).strip().lower() != "noun"
                    and bool(_ft_words)
                    and not _ft_is_non_verbal_idiom
                    and _ft_words[0] not in {"a", "an", "the", "in", "on", "at", "by", "for", "with", "from", "to", "of"}
                    and bool(cls._wordnet_pos(_ft_words[0]) & {"v"})
                )
            )
        )
        be_led_slot_hint = (
            " (Bare-infinitive 'be' phrase slot required: precede '____' with infinitive 'to ____' "
            "or a modal verb 'can/will/would/should/must/may/might ____' — NEVER place '____' after "
            "finite 'am/is/are/was/were/been' or directly after a bare subject without a modal)."
        )
        non_base_verb_slot_hint = ""
        if canonical_pos in ("verb", "phrase") and not is_base_verb_slot and not is_be_led_phrase:
            if verb_form_tag == "VBN" and not _frame_has_vbn_aux:
                _vbn_frame_has_direct_obj = bool(
                    cloze_slot_frame
                    and re.search(
                        r"_{2,}\s+(?:\[(?:someone|somebody|something|sb|sth|someone/something|something/someone|person/group|noun)[^\]]*\]|(?:a|an|the|his|her|their|its|our|my|your)\s+[a-z])",
                        cloze_slot_frame.lower(),
                    )
                )
                if _vbn_frame_has_direct_obj:
                    non_base_verb_slot_hint = (
                        f" (Active past participle verb slot required for '{final_target}': place 'has/have/had' "
                        "immediately before '____' — NEVER use passive 'is/are/was/were/been' before a direct object)."
                    )
                else:
                    non_base_verb_slot_hint = (
                        f" (Past participle verb slot required for '{final_target}': place active 'has/have/had' "
                        "or passive 'is/are/was/were' (without a following direct object) immediately before '____')."
                    )
            elif verb_form_tag == "VBD":
                non_base_verb_slot_hint = (
                    f" (Simple past-tense verb slot required for '{final_target}': place '____' directly after the subject "
                    "as a simple past verb — do not put 'have/has/had' or 'to' before '____')."
                )
            elif verb_form_tag == "VBZ":
                non_base_verb_slot_hint = (
                    f" (Present 3rd-person singular '-s' verb slot required for '{final_target}': place '____' directly after "
                    "a singular subject — do not put any modal or 'to' before '____')."
                )
            elif verb_form_tag == "VBG":
                non_base_verb_slot_hint = (
                    f" (Present participle / '-ing' verb slot required for '{final_target}': place '____' after a preposition "
                    "or progressive 'is/are/was/were')."
                )

        if is_plural_noun and cloze_slot_frame:
            cloze_slot_frame = re.sub(
                r"\b(have|has|had)\s+the\s+(_{2,})\b",
                r"\1 \2",
                cloze_slot_frame,
                flags=re.IGNORECASE,
            ).strip()
        elif has_mixed_vc_initials and cloze_slot_frame and not is_plural_noun:
            cloze_slot_frame = re.sub(r"\b(?:a|an)\s+_{2,}\b", "a(n) ____", cloze_slot_frame, flags=re.IGNORECASE).strip()

        is_bound_phrase_slot = (
            not half_slice_target
            and any(v == "phrase_slot_peer" for v in (dist_meta or {}).values())
        )
        _bound_phrase_surface = ""
        if is_bound_phrase_slot:
            _bound_src = it.get("quote") or it.get("raw_quote") or ldoce_pattern_example or ""
            _bound_tpl = cls.extract_bound_phrase_slot_template(
                _bound_src,
                w_lower,
                canonical_pos,
                anchor=anchor,
                anchor_type=anchor_type,
            )
            if _bound_tpl:
                _bound_phrase_surface = _bound_tpl.replace("____", final_target)

        if cloze_slot_frame and not _is_cxn_family and anchor_downgrade != "sense_recognition":
            _rt_ok, _ = cls.validate_cloze_slot_frame_roundtrip(
                cloze_slot_frame, final_target, canonical_pos
            )
            if not _rt_ok:
                if canonical_pos in ("adv", "function_word") and anchor_type == "discourse":
                    cloze_slot_frame = "____, ..."
                else:
                    anchor_downgrade = "sense_recognition"

        if (
            (anchor_downgrade == "sense_recognition" or not cloze_slot_frame)
            and canonical_pos in ("noun", "verb", "adj", "adv")
            and not half_slice_target
            and not is_quantifier_frame
        ):
            _rescued_min = cls._project_sense_minimal_slot(
                locked_sense=locked_sense,
                final_target=final_target,
                base_word=w_lower,
                canonical_pos=canonical_pos,
                distractors=dist_list,
                is_plural_noun=is_plural_noun,
                is_pure_uncountable=is_pure_uncountable_target,
                has_mixed_vc_initials=has_mixed_vc_initials,
                best_pattern=best_pattern,
            )
            if _rescued_min:
                cloze_slot_frame = _rescued_min
                anchor_downgrade = None

        if anchor_downgrade == "sense_recognition":
            cloze_slot_frame = None
            stem_core = "Write a natural sentence matching the Definition above."
        elif cloze_slot_frame:
            if not _is_cxn_family:
                # Expand leading and mid-frame contracted clitics (e.g. "... 's a(n) ____" -> "... is a(n) ____")
                cloze_slot_frame = re.sub(r"^\.\.\.\s+'s\b", "... is", cloze_slot_frame)
                cloze_slot_frame = re.sub(r"^\.\.\.\s+'re\b", "... are", cloze_slot_frame)
                cloze_slot_frame = re.sub(r"^\.\.\.\s+'ve\b", "... have", cloze_slot_frame)
                cloze_slot_frame = re.sub(r"^\.\.\.\s+'m\b", "... am", cloze_slot_frame)
                cloze_slot_frame = re.sub(r"^\.\.\.\s+'ll\b", "... will", cloze_slot_frame)
                cloze_slot_frame = re.sub(r"\s+'ll\b", " will", cloze_slot_frame)
                cloze_slot_frame = re.sub(r"\s+'ve\b", " have", cloze_slot_frame)
                cloze_slot_frame = re.sub(r"\s+'re\b", " are", cloze_slot_frame)
            # Resolve any remaining metasyntax brackets ('[sb]', '[sb/sth]', '[sth]', '[doing sth]', 'to do [sth]')
            # and dangling trailing copula infinitive (`to be`) uniformly across all frames.
            cloze_slot_frame = re.sub(r"\bto\s+do\s+\[sth\]", "to [verb]", cloze_slot_frame, flags=re.IGNORECASE)
            cloze_slot_frame = re.sub(r"\bto\s+be\s*$", "to [verb]", cloze_slot_frame, flags=re.IGNORECASE)
            cloze_slot_frame = re.sub(r"\[doing\s+sth\]", "[doing something]", cloze_slot_frame, flags=re.IGNORECASE)
            cloze_slot_frame = re.sub(r"\[sb\]", "[someone]", cloze_slot_frame, flags=re.IGNORECASE)
            cloze_slot_frame = re.sub(r"\[(?:sb/sth|sth/sb)\]", resolved_obj_anim, cloze_slot_frame, flags=re.IGNORECASE)
            cloze_slot_frame = re.sub(r"\[sth\]", "[something]", cloze_slot_frame, flags=re.IGNORECASE)

            if canonical_pos == "adj" and cloze_slot_frame:
                anchor, anchor_type = cls._reconcile_adj_anchor_with_frame(
                    cloze_slot_frame, anchor, anchor_type
                )
                if anchor_type == "modified_noun":
                    is_copula_adj = False
            elif canonical_pos == "verb" and cloze_slot_frame and not half_slice_target:
                new_anchor, new_anchor_type = cls._reconcile_verb_anchor_with_frame(
                    cloze_slot_frame, anchor, anchor_type
                )
                if (new_anchor, new_anchor_type) != (anchor, anchor_type):
                    anchor, anchor_type = new_anchor, new_anchor_type
                    _ls_ex_v = ((locked_sense.get("examples") or [None])[0] if isinstance(locked_sense, dict) else None)
                    _s2_q_v = (
                        re.sub(r"\[verb\]", "do", cloze_slot_frame.replace("____", final_target), flags=re.I)
                        if cloze_slot_frame and "____" in cloze_slot_frame
                        else (ldoce_pattern_example or best_pattern or _ls_ex_v or "")
                    )
                    bad_bases = {
                        b for b, f in zip(_base_options, final_options)
                        if f.lower() != final_target.lower()
                        and cls.double_key_collision(
                            final_target, f, anchor, anchor_type, pos="verb", quote=_s2_q_v
                        )[0]
                    }
                    if bad_bases:
                        filtered_base_dists = [d for d in distractors if d not in bad_bases]
                        distractors, dist_meta = _clear_and_refill_distractors(
                            filtered_base_dists, dist_meta, extra_exclude=bad_bases
                        )
                        distractors3 = distractors[:3]
                        slot = min(slot, len(distractors3))
                        correct_answer_index = slot
                        _base_options = distractors3[:slot] + [slot_target] + distractors3[slot:]
                        inflection_desc, final_options, final_target, verb_form_tag = cls._reconcile_prescribed_inflection(
                            base_options=_base_options,
                            target_index=correct_answer_index,
                            target_word=slot_target,
                            canonical_pos=canonical_pos,
                            inflection_desc=_orig_inflection_desc,
                            authentic_example=ldoce_pattern_example,
                            quote=it.get("quote") or it.get("raw_quote"),
                        )
                        if final_options:
                            correct_answer_index = next(
                                (i for i, o in enumerate(final_options) if o.lower() == final_target.lower()),
                                min(correct_answer_index, len(final_options) - 1),
                            )
                        _form_remap = {b: f for b, f in zip(_base_options, final_options)}
                        dist_meta = {_form_remap.get(k, k): v for k, v in dist_meta.items()}
                        dist_list = [opt for opt in final_options if opt.lower() != final_target.lower()]

            _NON_VERB_FRAME_HEADS = {
                "in", "on", "at", "by", "with", "from", "to", "for", "of", "as",
                "into", "onto", "upon", "out", "off", "up", "down", "over", "under",
                "after", "before", "without", "within", "between", "among", "through",
                "during", "against", "about", "around", "across", "behind", "beyond",
                "despite", "except", "like", "near", "since", "than", "towards", "toward",
                "until", "via", "and", "or", "but", "if", "when", "while", "because",
            }
            m_adj_noun = re.search(r"_{2,}\s+([a-zA-Z]+)\b", cloze_slot_frame) if canonical_pos == "adj" else None
            if m_adj_noun and m_adj_noun.group(1).lower() in _NON_VERB_FRAME_HEADS:
                m_adj_noun = None
            m_verb_det_noun = (
                re.match(r"^\.\.\.\s+([a-zA-Z]+(?:\s+[a-zA-Z]+)?)\s+(a|an|the|each|every)\s+_{2,}$", cloze_slot_frame.strip())
                if canonical_pos == "noun"
                else None
            )
            if m_verb_det_noun and m_verb_det_noun.group(1).strip().split()[0].lower() in _NON_VERB_FRAME_HEADS:
                m_verb_det_noun = None
            if m_verb_det_noun and not is_plural_noun:
                verb_part = m_verb_det_noun.group(1).strip()
                det_part = m_verb_det_noun.group(2).strip()
                v_toks = verb_part.split()
                v_past_first = cls._inflect_verb(v_toks[0], "VBD") if v_toks else ""
                v_past = " ".join([v_past_first] + v_toks[1:]) if v_past_first and v_past_first.lower() != v_toks[0].lower() else ""
                ex_low_v = (ldoce_pattern_example or "").lower()
                chosen_verb_part = v_past if (v_past and re.search(rf"\b{re.escape(v_past.lower())}\b", ex_low_v)) else verb_part
                cloze_slot_frame = f"... {chosen_verb_part} {det_part} ____"
                stem_core = f"Fit into frame '{cloze_slot_frame}'."
            else:
                stem_core = f"Fit into frame '{cloze_slot_frame}'."
                _frame_already_has_vbn_aux = bool(
                    verb_form_tag == "VBN"
                    and re.search(
                        r"\b(?:has|have|had|is|are|was|were|been|be|got|get|feel|felt|seem|seemed|appear|appeared|look|looked|become|became|remain|remained|stay|stayed)\b",
                        cloze_slot_frame.lower(),
                    )
                )
                _frame_already_has_vbg_gov = bool(
                    verb_form_tag == "VBG"
                    and re.search(
                        r"\b(?:of|in|on|at|for|from|by|with|without|about|after|before|into|upon|is|are|was|were|been|be|keep|kept|start|started|stop|stopped|avoid|avoided|enjoy|enjoyed|finish|finished)\b",
                        cloze_slot_frame.lower(),
                    )
                )
                plural_noun_slot_hint = (
                    f" (Plural noun slot ('{final_target}'): keep natural plural grammar.)"
                )
                if is_quantifier_frame and quant_head_noun:
                    stem_core += f" (Quantifier head noun slot: blank only '{quant_head_noun}' inside '{w_lower}')."
                elif half_slice_target:
                    stem_core += f" (Collocation slot: blank only '{half_slice_target}' inside expression '{w_lower}')."
                elif is_bound_phrase_slot and _bound_phrase_surface:
                    stem_core += f" (Set phrase: '{_bound_phrase_surface}' — blank only '{final_target}')."
                elif is_plural_noun and not re.search(r"\b(?:several|many|few|fewer|two|three|four|these|those|various)\s+_{2,}", cloze_slot_frame.lower()):
                    stem_core += plural_noun_slot_hint
                elif is_copula_adj and not _frame_has_copula:
                    stem_core += " (Complete predicate required: stem MUST include the linking verb so the adjective predicate is complete; NEVER place before a noun)."
                elif is_attributive_only_adj and not m_adj_noun:
                    stem_core += " (Attributive pre-noun slot required: place '____' directly before a modified noun; NEVER use after a linking verb)."
                elif is_be_led_phrase and not re.search(r"\b(?:to|will|would|can|could|may|might|should|must)\s+_{2,}", cloze_slot_frame.lower()):
                    stem_core += be_led_slot_hint
                elif is_base_verb_slot:
                    _has_left_aux_in_frame = bool(
                        re.search(
                            r"\b(?:to|will|would|can|could|may|might|should|must|do|does|did|let|make|made|help|helped)\s+(?:[a-z]+\s+)?_{2,}",
                            cloze_slot_frame.lower(),
                        )
                    )
                    if ("one's" in final_target.lower() or "oneself" in final_target.lower()) and not _has_left_aux_in_frame:
                        stem_core += (
                            " (Base-form verbal idiom that already includes 'one's': place '____' after 'to' or a modal verb)."
                        )
                    elif not _has_left_aux_in_frame:
                        stem_core += " (Base-form verb slot: use after a modal verb, infinitive 'to', or a plural/1st-person subject — never after singular 'he/she/it' or 'ended up')."
                elif non_base_verb_slot_hint and not _frame_already_has_vbn_aux and not _frame_already_has_vbg_gov:
                    stem_core += non_base_verb_slot_hint
        elif best_pattern:
            stem_core = "Fit into the Required Stem Frame above."
            if is_plural_noun:
                stem_core += (
                    f" (Plural noun slot ('{final_target}'): keep natural plural grammar.)"
                )
            elif is_copula_adj:
                stem_core += " (Complete predicate required: stem MUST include the linking verb; NEVER place before a noun)."
            elif is_attributive_only_adj:
                stem_core += " (Attributive pre-noun slot required: place '____' directly before a modified noun; NEVER use after a linking verb)."
            elif is_be_led_phrase:
                stem_core += be_led_slot_hint
            elif is_base_verb_slot:
                stem_core += " (Base-form verb slot: use after a modal verb, infinitive 'to', or a plural/1st-person subject — never after singular 'he/she/it' or 'ended up')."
            elif non_base_verb_slot_hint:
                stem_core += non_base_verb_slot_hint
        else:
            stem_core = "Write a natural sentence containing '____' that matches the Definition above."
            if is_plural_noun:
                stem_core += (
                    f" (Plural noun slot ('{final_target}'): keep natural plural grammar.)"
                )
            elif is_copula_adj:
                stem_core += " (Complete predicate required: stem MUST include a linking/copular verb; NEVER place before a noun)."
            elif is_attributive_only_adj:
                stem_core += " (Attributive pre-noun slot required: place '____' directly before a modified noun; NEVER use after a linking verb)."
            elif is_be_led_phrase:
                stem_core += be_led_slot_hint
            elif is_base_verb_slot:
                stem_core += " (Base-form verb slot: use after a modal verb, infinitive 'to', or a plural/1st-person subject — never after singular 'he/she/it' or 'ended up')."
            elif non_base_verb_slot_hint:
                stem_core += non_base_verb_slot_hint

        if _is_npi_sense:
            stem_core += " (Negative/modal polarity usage: usually used with 'can't / couldn't / don't' or in questions.)"
        if canonical_pos == "verb" and cloze_slot_frame:
            _intrans_prep_m = re.search(
                r"_{2,}\s+(for|into|to|on|in|at|with|from|about|over|upon|against|through)\b",
                str(cloze_slot_frame),
                re.I,
            )
            if _intrans_prep_m:
                _ip = _intrans_prep_m.group(1).lower()
                stem_core += (
                    f" (Intransitive slot: place '{_ip}' immediately after '____' "
                    "with NO direct object in between.)"
                )

        if "one's" in w_lower.split():
            m_poss_sync = re.search(r"\b(her|his|their|its)\b", final_target.lower())
            if m_poss_sync:
                _sync_poss = m_poss_sync.group(1)
                _ant_hint = (
                    "a female person ('she/her')"
                    if _sync_poss == "her"
                    else ("a male person ('he/him')" if _sync_poss == "his" else ("a plural subject ('they/them')" if _sync_poss == "their" else "a singular thing ('it')"))
                )
                stem_core += (
                    f" (Whole-idiom slot already contains '{_sync_poss}' as in '{final_target}': "
                    f"ensure the sentence includes {_ant_hint} for '{_sync_poss}' to refer to, and NEVER repeat '{_sync_poss}' or the idiom's tail noun outside '____')."
                )

        _NON_INDIVIDUAL_COLLECTIVE_NOUNS = {
            "staff", "personnel", "workforce", "police", "cattle",
            "poultry", "clergy", "clientele", "livestock", "foliage", "gentry",
        }
        _blank_after_prep = bool(
            cloze_slot_frame
            and re.search(
                r"\b(?:"
                r"a|an|each|every|either|neither|one|"
                r"the|this|that|these|those|"
                r"his|her|their|our|your|my|its|own|"
                r"no|little|much|less|more|some|any|enough|sufficient|ample|"
                r"several|many|few|fewer|both|all|"
                r"of|on|in|at|for|with|from|by|to|into|under|over|through|without|about|against|towards|upon"
                r")\s+____",
                cloze_slot_frame.lower(),
            )
        )
        _blank_after_bare_prep = bool(
            cloze_slot_frame
            and re.search(
                r"\b(?:of|on|in|at|for|with|from|by|to|into|under|over)\s+____",
                cloze_slot_frame.lower(),
            )
        )
        is_non_individual_collective = (
            canonical_pos == "noun"
            and final_target.lower() in _NON_INDIVIDUAL_COLLECTIVE_NOUNS
            and not is_plural_noun
        )
        if is_non_individual_collective and not _blank_after_bare_prep:
            stem_core += (
                f" (Collective noun slot ('{final_target}'): treat as a group, not a single countable individual.)"
            )
        elif has_uncountable_contrast_foil and not _blank_after_prep:
            if is_plural_noun:
                stem_core += (
                    " (Countability contrast: include an explicit plural cue — plural verb or plural determiner — "
                    "so the uncountable option is grammatically excluded.)"
                )
            elif not re.search(r"\bthe\s+_{2,}", (cloze_slot_frame or "").lower()):
                stem_core += (
                    " (Countability contrast: use a singular countable cue such as 'a(n) ____' "
                    "so the uncountable option is grammatically excluded.)"
                )
        elif (
            is_pure_uncountable_target
            and not _blank_after_prep
            and not re.search(r"\b(?:a|an|a\(n\))\s+_{2,}", (cloze_slot_frame or "").lower())
        ):
            stem_core += (
                f" (Uncountable noun slot ('{final_target}'): keep natural uncountable/singular grammar.)"
            )

        if (
            canonical_pos == "noun"
            and w_lower.endswith("ics")
            and is_pedlex_plural
            and not re.search(
                r"\b(?:study|science|scientific|branch|subject|field|theory|art)\b",
                str(it.get("definition") or "").lower(),
            )
        ):
            stem_core += (
                f" (Concrete [plural] noun sense required for '{final_target}' matching \"{it.get('definition')}\": "
                "frame a concrete physical/commercial context with plural agreement where applicable — "
                "NEVER write an academic subject/university frame like 'department of ____', 'professor of ____', or 'study of ____')."
            )

        # Warn against leaking derivational root cognates (e.g. 'solve' when testing 'unsolved')
        if " " not in w_lower and len(w_lower) >= 6:
            for _pfx in ("un", "in", "im", "ir", "il", "dis", "non", "re", "mis", "over", "under"):
                if w_lower.startswith(_pfx) and len(w_lower) - len(_pfx) >= 4:
                    _stripped_base = w_lower[len(_pfx):].lstrip("-")
                    _base_lem = re.sub(r"(?:ed|ing|s|es|ly|able|ible)$", "", _stripped_base).lstrip("-")
                    if len(_base_lem) < 4:
                        _base_lem = _stripped_base
                    _is_hyphenated = w_lower.startswith(f"{_pfx}-")
                    _is_valid_base = bool(cls.get_ldoce_entry(_base_lem)) or _is_hyphenated
                    if _is_valid_base and _base_lem not in {"duce", "ceive", "quire", "late", "peat", "sult", "fuse", "turn", "veal", "member", "lieve"}:
                        if _base_lem == _stripped_base:
                            stem_core += f" (Do NOT use root cognates like '{_stripped_base}' anywhere in the stem)."
                        else:
                            stem_core += f" (Do NOT use root cognates like '{_base_lem}' or '{_stripped_base}' anywhere in the stem)."
                    break

        _is_passive_or_copular_frame = bool(
            re.search(
                r"\b(?:is|are|was|were|be|been|become|became|seem|seemed|look|looked|feel|felt|get|got)\s+_{2,}",
                (cloze_slot_frame or "").lower(),
            )
        )
        if canonical_pos == "verb" and cls.is_object_experiencer_psych_verb(w_lower):
            if _is_passive_or_copular_frame:
                stem_core += (
                    " (Experiencer '-ed' slot: the person subject feels the emotion, e.g. 'be ____ by/with'.)"
                )
            else:
                stem_core += (
                    " (Causative psych-verb: the subject — a thing, idea, or event — "
                    "causes the feeling in the person object.)"
                )
        elif canonical_pos == "adj" and w_lower.endswith("ed") and cls._psych_verb_lemma_from_ed_adj(w_lower):
            stem_core += (
                " (Experiencer '-ed' slot: the person subject feels the emotion, e.g. 'be ____ by/with'.)"
            )

        task_parts = [stem_core]

        # Sense Guard for non-primary polysemous senses when the slot frame lacks strong disambiguating content cues
        if canonical_pos in ("noun", "verb", "adj") and " " not in w_lower and skeleton_definition:
            _sg_ent = cls.get_ldoce_entry(w_lower)
            _sg_senses = (_sg_ent or {}).get("senses") or []
            if len(_sg_senses) > 1:
                _sg_s0 = re.sub(r"^(?:\[[^\]]+\]\s*)+", "", str(_sg_senses[0].get("definition") or "")).strip()
                _sg_locked = re.sub(r"^(?:\[[^\]]+\]\s*)+", "", str(skeleton_definition or "")).strip()
                _sg_s0_low = _sg_s0.lower()
                _sg_locked_low = _sg_locked.lower()
                if _sg_s0_low and _sg_locked_low and _sg_locked_low != _sg_s0_low and _sg_s0_low not in _sg_locked_low and _sg_locked_low not in _sg_s0_low:
                    _sg_stop = {
                        "the", "a", "an", "their", "his", "her", "its", "our", "my", "your",
                        "another", "each", "every", "very", "to", "in", "on", "at", "of", "for", "with",
                        "by", "from", "as", "is", "was", "are", "were", "be", "been", "being",
                        "something", "someone", "somebody", "that", "this", "it", "they", "verb",
                    }
                    _sg_content = [
                        t for t in re.findall(r"[a-zA-Z]+", cloze_slot_frame or "")
                        if t.lower() not in _sg_stop
                    ]
                    if len(_sg_content) <= 2:
                        def _trim_sense_gloss(text: str, limit: int = 65) -> str:
                            t = text.strip()
                            if len(t) <= limit:
                                return t.rstrip(" ,;.")
                            trimmed = t[:limit].rsplit(" ", 1)[0].rstrip(" ,;.([")
                            if trimmed.count("(") > trimmed.count(")"):
                                trimmed = trimmed[: trimmed.rfind("(")].rstrip(" ,;.")
                            return trimmed or t[:limit].rstrip(" ,;.")

                        _s0_short = _trim_sense_gloss(_sg_s0)
                        _lk_short = _trim_sense_gloss(_sg_locked)
                        if _s0_short and _lk_short:
                            task_parts.append(
                                f"(Sense Guard: lock to '{_lk_short}' — do NOT use primary sense '{_s0_short}')."
                            )


        ctx.anchor = anchor
        ctx.anchor_downgrade = anchor_downgrade
        ctx.anchor_type = anchor_type
        ctx.best_pattern = best_pattern
        ctx.correct_answer_index = correct_answer_index
        ctx.dist_list = dist_list
        ctx.dist_meta = dist_meta
        ctx.distractors = distractors
        ctx.distractors3 = distractors3
        ctx.final_options = final_options
        ctx.final_target = final_target
        ctx.inflection_desc = inflection_desc
        ctx.slot = slot
        ctx.verb_form_tag = verb_form_tag
        st.base_options = _base_options
        st.form_remap = _form_remap
        st.cloze_slot_frame = cloze_slot_frame
        st.is_bound_phrase_slot = is_bound_phrase_slot
        st.task_parts = task_parts

    @classmethod
    def _stage4_post_frame_double_key_gate(
        cls,
        ctx: SkeletonContext,
        st: _AssemblyState,
        used_distractors: Set[str],
    ) -> None:
        anchor = ctx.anchor
        anchor_type = ctx.anchor_type
        best_pattern = ctx.best_pattern
        canonical_pos = ctx.canonical_pos
        correct_answer_index = ctx.correct_answer_index
        dist_list = ctx.dist_list
        dist_meta = ctx.dist_meta
        dist_str = ctx.dist_str
        distractors = ctx.distractors
        distractors3 = ctx.distractors3
        final_options = ctx.final_options
        final_target = ctx.final_target
        half_slice_target = ctx.half_slice_target
        inflection_desc = ctx.inflection_desc
        is_plural_noun = ctx.is_plural_noun
        is_quantifier_frame = ctx.is_quantifier_frame
        it = ctx.it
        ldoce_pattern_example = ctx.ldoce_pattern_example
        locked_sense = ctx.locked_sense
        slot = ctx.slot
        slot_target = ctx.slot_target
        verb_form_tag = ctx.verb_form_tag
        w_lower = ctx.w_lower
        _base_options = st.base_options
        _orig_inflection_desc = st.orig_inflection_desc
        _form_remap = st.form_remap
        cloze_slot_frame = st.cloze_slot_frame

        def _clear_and_refill_distractors(
            curr_distractors: List[str],
            curr_meta: Dict[str, str],
            extra_exclude: Optional[Set[str]] = None,
        ) -> Tuple[List[str], Dict[str, str]]:
            return cls._clear_and_refill_distractors(
                ctx, curr_distractors, curr_meta, used_distractors, extra_exclude=extra_exclude
            )

        # Universal Post-Frame Double-Key Exit Gate: re-screen options against the final synchronized
        # anchor & anchor_type before building discriminator notes and final blueprint output.
        if (
            canonical_pos in ("noun", "verb", "adj", "adv")
            and not half_slice_target
            and not is_quantifier_frame
            and not is_plural_noun
        ):
            ctx.anchor = anchor
            ctx.anchor_type = anchor_type
            _frame_gov_verb = None
            if canonical_pos == "noun" and cloze_slot_frame:
                _m_fgv = re.search(
                    r"\b([a-z]{3,})\s+(?:a\(n\)|a|an|the|his|her|their|its|our|my|your)\s+_{2,}",
                    cloze_slot_frame.lower(),
                )
                if _m_fgv:
                    _fgv_raw = _m_fgv.group(1)
                    _FGV_NON_VERBS = {
                        "has", "have", "had", "is", "are", "was", "were", "been", "being",
                        "will", "would", "can", "could", "should", "must", "may", "might",
                        "with", "from", "into", "for", "about", "over", "under", "after",
                        "before", "through", "between", "against", "without", "within",
                        "upon", "onto", "until", "during", "among", "around", "behind",
                        "beyond", "despite", "except", "like", "near", "past", "since",
                        "toward", "towards", "that", "this", "what", "which", "when",
                        "where", "while", "and", "but", "not",
                    }
                    if _fgv_raw not in _FGV_NON_VERBS:
                        _fgv_lem = cls.lemma_of(_fgv_raw) or _fgv_raw
                        if _fgv_lem != str(anchor or "").lower():
                            _frame_gov_verb = _fgv_lem

            _is_passive_vbn_frame = (
                canonical_pos == "verb"
                and verb_form_tag == "VBN"
                and bool(re.search(r"\b(?:is|are|was|were|be|been)\s+_{2,}(?:\s+by)?\b", (cloze_slot_frame or "").lower()))
            )
            _dk_excluded: Set[str] = set()
            _ls_ex_eval = ((locked_sense.get("examples") or [None])[0] if isinstance(locked_sense, dict) else None)
            _s2_eval_q = (
                re.sub(r"\[verb\]", "do", cloze_slot_frame.replace("____", final_target or w_lower), flags=re.I)
                if cloze_slot_frame and "____" in cloze_slot_frame
                else (ldoce_pattern_example or best_pattern or _ls_ex_eval or "")
            )
            for _dk_pass in range(3):
                _colliding_dk = []
                for d in dist_list:
                    if _is_passive_vbn_frame:
                        _sc_pass, _ = cls.evaluate_syntactic_slot_clash(
                            w_lower, d.lower(), pos=canonical_pos, quote=(cloze_slot_frame or "").replace("____", w_lower)
                        )
                        if _sc_pass:
                            _colliding_dk.append(d)
                            continue
                    if (dist_meta or {}).get(d) in ("antonym", "countability_contrast_uncountable"):
                        continue
                    _dk1, _dk1_kind = cls.double_key_collision(
                        w_lower, d.lower(), anchor=anchor, anchor_type=anchor_type, pos=canonical_pos, quote=_s2_eval_q
                    )
                    _sc1, _sc1_r = cls.evaluate_syntactic_slot_clash(
                        w_lower, d.lower(), anchor=anchor, anchor_type=anchor_type, pos=canonical_pos, quote=_s2_eval_q
                    )
                    # Do not let unattested_prepositional_government_clash mask a direct double_key_prep collision
                    if _dk1 and (not _sc1 or (_dk1_kind == "double_key_prep" and _sc1_r == "unattested_prepositional_government_clash")):
                        _colliding_dk.append(d)
                        continue
                    if _frame_gov_verb:
                        _dk2, _ = cls.double_key_collision(
                            w_lower, d.lower(), anchor=_frame_gov_verb, anchor_type="verb", pos="noun", quote=_s2_eval_q
                        )
                        _sc2, _ = cls.evaluate_syntactic_slot_clash(
                            w_lower, d.lower(), anchor=_frame_gov_verb, anchor_type="verb", pos="noun", quote=_s2_eval_q
                        )
                        if _dk2 and not _sc2:
                            _colliding_dk.append(d)
                if not _colliding_dk:
                    break
                for _cd in _colliding_dk:
                    _cd_low = _cd.lower()
                    _dk_excluded.add(_cd_low)
                    _cd_lem = (cls.lemma_of(_cd_low) or "").strip().lower()
                    if _cd_lem:
                        _dk_excluded.add(_cd_lem)
                if _dk_pass < 2:
                    _kept_base = [
                        d for d in distractors
                        if d.lower() not in _dk_excluded
                        and (cls.lemma_of(d.lower()) or "").strip().lower() not in _dk_excluded
                    ]
                    distractors, dist_meta = _clear_and_refill_distractors(
                        _kept_base, dist_meta, extra_exclude=_dk_excluded
                    )
                    distractors3 = distractors[:3]
                    slot = min(slot, len(distractors3))
                    correct_answer_index = slot
                    _base_options = distractors3[:slot] + [slot_target] + distractors3[slot:]
                    inflection_desc, final_options, final_target, verb_form_tag = cls._reconcile_prescribed_inflection(
                        base_options=_base_options,
                        target_index=correct_answer_index,
                        target_word=slot_target,
                        canonical_pos=canonical_pos,
                        inflection_desc=_orig_inflection_desc,
                        authentic_example=ldoce_pattern_example,
                        quote=it.get("quote") or it.get("raw_quote"),
                    )
                    _form_remap = {b: f for b, f in zip(_base_options, final_options)}
                    dist_meta = {_form_remap.get(k, k): v for k, v in dist_meta.items()}
                else:
                    # Final pass: drop any remaining colliding distractors and backfill to 4 options
                    _drop_set = {d.lower() for d in _colliding_dk}
                    _kept_dist = [
                        o for o in final_options
                        if o.lower() != final_target.lower() and o.lower() not in _drop_set
                    ]
                    if len(_kept_dist) < 3:
                        _pos_ch = "v" if canonical_pos == "verb" else ("a" if canonical_pos == "adj" else ("r" if canonical_pos == "adv" else "n"))
                        _fb_excl = _dk_excluded | {w_lower, final_target.lower()} | {o.lower() for o in _kept_dist} | {str(u).lower() for u in used_distractors}
                        for _cand in cls.get_corpus_fallback_candidates(
                            target_word=w_lower,
                            pos=_pos_ch,
                            target_count=12,
                            exclude_words=_fb_excl,
                            prefer_initial_vowel=None,
                        ):
                            if len(_kept_dist) >= 3:
                                break
                            _c_low = _cand.lower()
                            if _c_low in _fb_excl:
                                continue
                            _dk_fb, _ = cls.double_key_collision(
                                w_lower, _c_low, anchor=anchor, anchor_type=anchor_type, pos=canonical_pos, quote=_s2_eval_q
                            )
                            if _dk_fb:
                                continue
                            _kept_dist.append(_cand)
                            _fb_excl.add(_c_low)
                    _kept_dist = _kept_dist[:3]
                    _base_fb = _kept_dist[:slot] + [slot_target] + _kept_dist[slot:]
                    inflection_desc, final_options, final_target, verb_form_tag = cls._reconcile_prescribed_inflection(
                        base_options=_base_fb,
                        target_index=min(slot, len(_kept_dist)),
                        target_word=slot_target,
                        canonical_pos=canonical_pos,
                        inflection_desc=_orig_inflection_desc,
                        authentic_example=ldoce_pattern_example,
                        quote=it.get("quote") or it.get("raw_quote"),
                    )
                if final_options:
                    correct_answer_index = next(
                        (i for i, o in enumerate(final_options) if o.lower() == final_target.lower()),
                        min(slot, len(final_options) - 1),
                    )
                dist_list = [opt for opt in final_options if opt.lower() != final_target.lower()]
                dist_str = ", ".join(dist_list)
                used_distractors.update(dist_list)


        ctx.correct_answer_index = correct_answer_index
        ctx.dist_list = dist_list
        ctx.dist_meta = dist_meta
        ctx.dist_str = dist_str
        ctx.distractors = distractors
        ctx.distractors3 = distractors3
        ctx.final_options = final_options
        ctx.final_target = final_target
        ctx.inflection_desc = inflection_desc
        ctx.slot = slot
        ctx.verb_form_tag = verb_form_tag
        st.base_options = _base_options

    @classmethod
    def _stage5_render_skeleton_blueprint(
        cls,
        ctx: SkeletonContext,
        st: _AssemblyState,
    ) -> Dict[str, Any]:
        anchor = ctx.anchor
        anchor_downgrade = ctx.anchor_downgrade
        anchor_source = ctx.anchor_source
        anchor_type = ctx.anchor_type
        best_pattern = ctx.best_pattern
        canonical_pos = ctx.canonical_pos
        correct_answer_index = ctx.correct_answer_index
        dist_list = ctx.dist_list
        dist_meta = ctx.dist_meta
        distractors = ctx.distractors
        final_options = ctx.final_options
        final_target = ctx.final_target
        half_slice_explanation = ctx.half_slice_explanation
        half_slice_target = ctx.half_slice_target
        inflection_desc = ctx.inflection_desc
        is_quantifier_frame = ctx.is_quantifier_frame
        it = ctx.it
        ldoce_cloze_frame = ctx.ldoce_cloze_frame
        ldoce_pattern_example = ctx.ldoce_pattern_example
        quant_head_noun = ctx.quant_head_noun
        quote_provenance = ctx.quote_provenance
        quote_shown_prep = ctx.quote_shown_prep
        quote_wordcount = ctx.quote_wordcount
        skeleton_definition = ctx.skeleton_definition
        slot_target = ctx.slot_target
        t_s_idx = ctx.t_s_idx
        verb_form_tag = ctx.verb_form_tag
        verb_requires_object = ctx.verb_requires_object
        w = ctx.w
        w_lower = ctx.w_lower
        _base_options = st.base_options
        cloze_slot_frame = st.cloze_slot_frame
        is_bound_phrase_slot = st.is_bound_phrase_slot
        task_parts = st.task_parts

        # Data-Driven Grammatical & Usage Discriminator: only emit in Micro-Task when it carries
        # a concrete grammatical slot constraint (`[...]`) or a sense-locked `Grammar Box:` rule
        target_base = quant_head_noun if is_quantifier_frame else (half_slice_target if half_slice_target else w_lower)
        dist_base_list = [
            o for o in _base_options
            if o.lower() not in {target_base.lower(), final_target.lower(), slot_target.lower()}
        ]
        dist_base_meta = {b: dist_meta.get(f) or dist_meta.get(b) for b, f in zip(_base_options, final_options)}
        discriminator_note = cls._semantic_discriminator_note(
            target_base,
            it.get("definition"),
            dist_base_list,
            dist_base_meta,
            pos=canonical_pos,
            sense_index=t_s_idx,
            quote=it.get("quote") or it.get("raw_quote")
        )
        if discriminator_note:
            # Strip generic non-grammatical Contrast labels ('polar opposite', 'orthographic look-alike', 'different degree/scale')
            # and target-side Grammar Box dictionary examples (redundant / conflicting with Required Stem Frame & Sense Guard).
            filtered_disc = re.sub(
                r"Contrast:\s*vs\s*'[^']+'\s*\((?:polar opposite of target meaning|orthographic look-alike / paronym with distinct meaning|different degree/scale or collocational frame|polar opposite)\)\.\s*",
                "",
                discriminator_note,
            ).strip()
            filtered_disc = re.sub(r"\s*Grammar Box:.*$", "", filtered_disc).strip()
            if filtered_disc:
                task_parts.append(filtered_disc)

        if canonical_pos == "function_word":
            _dist_lower = {str(d or "").strip().lower() for d in dist_list}
            _conj_direct_note = None
            if w_lower == "whether" and "if" in _dist_lower:
                _conj_direct_note = (
                    "Place '____' in a whether-only position (sentence-initial subject clause, "
                    "after a preposition, before 'to + verb', or '____ or not') so 'if' is grammatically ruled out."
                )
            elif w_lower == "albeit":
                _conj_direct_note = (
                    "Use '____' before a concise adjective, adverb, or prepositional phrase (not a full finite clause)."
                )
            elif w_lower in ("although", "though", "even though"):
                _conj_direct_note = (
                    "Never pair '____' with 'but' in the main clause; if using fronted adjective/adverb inversion "
                    "('Hard ____ he tried'), note that 'although' is ungrammatical."
                )
            elif w_lower == "because":
                _conj_direct_note = "Never pair '____' with 'so' in the main clause."
            elif w_lower == "lest":
                _conj_direct_note = (
                    "Use '____' to express 'for fear that' before a clause with a base verb or 'should + verb'."
                )
            if _conj_direct_note:
                task_parts.append(f"Direct: {_conj_direct_note}")

        micro_task = " ".join(task_parts)

        # Determine anchor source: "quote" if anchor appeared in authentic quote text, else "dictionary"
        anchor_source = None
        if anchor:
            if anchor_type == "prep":
                anchor_source = "quote" if quote_shown_prep else "dictionary"
            elif it.get("quote") and re.search(rf"\b{re.escape(anchor.lower())}\b", it["quote"].lower()):
                anchor_source = "quote"
            else:
                anchor_source = "dictionary"

        # Gate 3 (DROP_FALLBACK_HEAVY_ITEM) now executes in QuizSkeletonBuilderMixin after
        # LexicalDistractorProposer so eligible open-class and unindexed items can be rescued first.

        # Guard against symbolic distractors that already appear verbatim in cloze_slot_frame
        if canonical_pos in ("noun", "verb", "adj", "adv") and cloze_slot_frame and len(distractors) > 1:
            _fr_raw = re.sub(r"\[[^\]]*\]", " ", str(cloze_slot_frame))
            _fr_toks: Set[str] = set()
            for _ft in re.findall(r"\b[a-z]{2,}\b", _fr_raw.lower()):
                _fr_toks.add(_ft)
                _lem_ft = (cls.lemma_of(_ft) or "").strip().lower()
                if _lem_ft and len(_lem_ft) >= 2:
                    _fr_toks.add(_lem_ft)
            _kept_dists = [
                d for d in distractors
                if str(d).strip().lower() not in _fr_toks
                and (cls.lemma_of(str(d).strip().lower()) or "") not in _fr_toks
            ]
            if _kept_dists and len(_kept_dists) < len(distractors):
                distractors = _kept_dists

        if canonical_pos == "verb" and cloze_slot_frame:
            _m_slot_prep = re.search(r"____\s+([a-z]+)\b", cloze_slot_frame.lower())
            if (
                _m_slot_prep
                and _m_slot_prep.group(1) in cls._PATTERN_PREPS
                and cls._verb_has_intransitive_prep_pattern(w_lower, _m_slot_prep.group(1))
                and not cls._verb_has_transitive_prep_pattern(w_lower, _m_slot_prep.group(1))
            ):
                verb_requires_object = False

        _raw_pos = str(ctx.raw_pos or "").strip().lower()
        _mwe_label = (
            _raw_pos
            if _raw_pos in ("phrasal verb", "idiom", "collocation")
            else ("idiom" if anchor_type == "idiom" else "collocation")
        )
        _out_pos = _mwe_label if canonical_pos == "phrase" else canonical_pos
        if half_slice_target or is_bound_phrase_slot:
            _out_pos = (
                f"{canonical_pos} ({_mwe_label})"
                if canonical_pos in ("noun", "verb", "adj", "adv")
                else _mwe_label
            )

        if final_options:
            if not (
                0 <= correct_answer_index < len(final_options)
                and final_options[correct_answer_index].lower() == final_target.lower()
            ):
                correct_answer_index = next(
                    (i for i, o in enumerate(final_options) if o.lower() == final_target.lower()),
                    0,
                )

        return {
            "target_word": final_target,
            "base_headword": w,
            "part_of_speech": _out_pos,
            "is_multi_word": bool(canonical_pos == "phrase" or " " in w_lower),
            "inflection": inflection_desc,
            "verb_form_tag": verb_form_tag,
            "verb_requires_object": verb_requires_object,
            "context_anchor": anchor,
            "anchor_type": anchor_type,
            "anchor_source": anchor_source,
            # B2: 'anchor_downgrade' records that no collocation frame survived the gates,
            # so this item is planned as a sense-recognition item and the writer is told not
            # to invent an anchor. None means an ordinary frame-driven cloze.
            "anchor_downgrade": anchor_downgrade,
            "item_type": anchor_downgrade or "cloze",
            "authentic_example": ldoce_pattern_example,
            "best_pattern": best_pattern,
            "cloze_slot_frame": cloze_slot_frame,
            "cloze_frame_prototype": ldoce_cloze_frame,
            "micro_task": micro_task,
            "distractor_mechanisms": dist_meta,
            "prescribed_options": final_options,
            "correct_answer_index": correct_answer_index,
            "definition": skeleton_definition,
            "explanation": half_slice_explanation or "",
            # Quote provenance tiering: 'candidate_quote' is the raw curriculum quote and
            # is display-only when 'quote_provenance' == 'weak'; only 'licensed_quote' was
            # strong enough to license sense-locking, anchors and valency evidence.
            "candidate_quote": it.get("raw_quote") or it.get("quote") or "",
            "licensed_quote": it.get("quote") or "",
            "quote_provenance": quote_provenance,
            "quote_wordcount": quote_wordcount,
        }
