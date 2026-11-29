"""Route labels from the triage observations, each traced to case, field and action.

Every check on every case ends in one of four states — ``fired``, ``clear``,
``untested`` (with the reason) or ``not_applicable`` (the field has no meaning
on this task) — so a missing measurement is never read as a negative one.

* **H** (output or grading suspect): the answer-extraction and termination
  audits. Fields defined through the gold answer or the FAIL label
  (``extraction_suspect``, ``extraction_point_miss``) route cases to an audit
  but are excluded from the FAIL-vs-PASS routing signal, which they would
  produce by construction. Truncation fields are untested when the host, not
  the backend, supplied ``finish_reason``.
* **N** (an answer that should change with the media does not): only a real
  swap with a non-empty baseline answer counts, and on few-answer tasks only a
  counterfactual donor (the same question's gold on that media differs from the model's answer);
  a content-only swap there, or a swap that fell back to drop, leaves N untested.
  On other tasks a content-only swap counts unless the model's answer is a
  common gold (:func:`common_answers`: at least 2% of DISCOVERY has it, as
  yes/no or a small count does on ChartQA): on unrelated media such an answer
  may well be right again, so N stays untested on that case.
* **U** (an answer that moves): two parts, both required. ``self_consistency``
  samples at the host's sampling settings against the Stage-0 answer (greedy
  settings leave it untested: identical samples are not a measurement), and
  ``prompt_contrast`` wrappers that keep the question verbatim against the
  re-asked baseline (a wrapper whose answer is unreadable is an invalid
  control, not an unstable answer). Answers are compared by the task's answer
  key under its agreement rule (two numbers within the task's tolerance of each
  other are one answer, as its grader would hold), never graded against the
  gold. Any readable answer that differs fires U. On a task whose outputs
  commit to no categorical answer (open captions) U is not applicable: there
  is no answer to compare, and its two steps do not run.
* **S** (a stable failure): a FAIL case on which every required check ran and
  none fired — H, N (cases with media) and both U parts (tasks whose outputs
  commit to an answer). S is an
  investigation route, not a cause; the S readings attached to every case
  (the threshold instruction, the question word on the media tokens, how early
  the model's own answer was readable) are descriptive.
* **X**: no route fired and a required check is missing, with the reasons. A
  missing check never makes a case S. A PASS case with every check clear has
  no route (it is a stable control).

``attention_knockout`` is not a route: its per-case margins and fidelity
verdict are attached to each case as the first N-layer measurement.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from typing import Any, Callable, cast

from evalrx.analyzers.perturbation.prompt_contrast import _norm_answer
from evalrx.core.case import MEDIA_SLOTS
from evalrx.eval_agent.triage.actions import OK, Observation
from evalrx.eval_agent.triage.evidence import StepEvidence, pick
from evalrx.stats.intervals import newcombe_interval

FIRED, CLEAR, UNTESTED, NOT_APPLICABLE = "fired", "clear", "untested", "not_applicable"

#: (analyzer, field, label link, kind). A label link names what the field's
#: definition already reads besides the model output.
H_FIELDS: tuple[tuple[str, str, "str | None", str], ...] = (
    ("answer_extraction_audit", "extraction_suspect", "FAIL label + gold", "flag"),
    ("answer_extraction_audit", "extraction_point_miss", "gold", "flag"),
    ("answer_extraction_audit", "output_truncated", None, "truncation"),
    ("answer_extraction_audit", "gave_up", None, "flag"),
    ("termination_audit", "looks_truncated", None, "truncation"),
    ("termination_audit", "termination_class", None, "class"),
    ("termination_audit", "gave_up", None, "flag"),
)
_FIRING_CLASSES = {"truncated", "degenerate", "gave_up"}
_KNOCKOUT_FIELDS = ("ko_margin_clean", "ko_delta_full", "ko_rel_drop_full", "ko_flips_top1",
                    "ko_delta_early", "ko_delta_mid", "ko_delta_late")
_EMBED_FIELDS = ("el_query_word", "el_query_sim", "el_frac_specific")
_PATCHSCOPE_FIELDS = ("ps_final_prob", "ps_peak_prob", "ps_peak_depth_frac", "ps_late_drop",
                      "ps_first_depth_frac", "ps_media_query_hits", "ps_media_query_found")

AnswerFn = Callable[[Any, str], "str | None"]
#: ``(case, candidate, reference) -> bool``: whether two answer keys are one answer for the case.
AgreeFn = Callable[[Any, str, str], bool]

#: The plan steps the H/N/U checks (and so the routes, S and X) are read from.
#: Every other step only adds descriptive readings to a case.
ROUTE_STEPS = frozenset({"answer_extraction_audit", "termination_audit", "modality_ablation",
                         "self_consistency", "prompt_reword"})


def default_answer(case: Any, text: str) -> str:
    """Coarse answer key when the host gives none: yes/no, else a normalised prefix."""
    return _norm_answer(str(text or ""))


def commits_to_answers(cases: Any, answer_fn: "AnswerFn | None") -> bool:
    """Whether the task's outputs commit to a categorical answer: *answer_fn* gives ``None`` on a task
    with none (open captions), whatever the output. Read off the Stage-0 outputs, no model call."""
    answer = answer_fn or default_answer
    cases = list(cases)
    return not cases or any(answer(c, str(getattr(c, "observed", "") or "")) is not None for c in cases)


#: A gold answer at least this share of DISCOVERY has is common: on unrelated media it may well be the
#: right answer again, so an unchanged one after a content-only swap is no N evidence.
COMMON_ANSWER_SHARE = 0.02


def common_answers(cases: Any, answer_fn: "AnswerFn | None" = None,
                   share: float = COMMON_ANSWER_SHARE) -> dict[str, float]:
    """The gold answers (as answer keys) that at least *share* of *cases* have, with their shares.

    Read off the cases' golds, never an output; ``{}`` on a task with no categorical answer.
    """
    answer = answer_fn or default_answer
    cases = list(cases)
    keys: Counter = Counter()
    for case in cases:
        gold = (getattr(case, "metadata", None) or {}).get("gold", getattr(case, "expected", None))
        if isinstance(gold, (list, tuple)):
            gold = gold[0] if gold else None
        key = None if gold is None else answer(case, str(gold))
        if key:
            keys[key] += 1
    return {k: round(n / len(cases), 4) for k, n in sorted(keys.items()) if n / len(cases) >= share}


def exact_answer(case: Any, candidate: str, reference: str) -> bool:
    """Agreement rule when the host gives none: the keys are equal."""
    return candidate == reference


def _answer_clusters(case: Any, keys: list[str], base: str, agree: AgreeFn) -> tuple[int, dict[str, int]]:
    """How many of *keys* agree with *base*, and the rest clustered: each remaining answer joins the
    most frequent key it agrees with (most frequent first, ties by key), so an answer the model gives
    in several nearby roundings is counted once, as one rival. Under :func:`exact_answer` the
    clusters are the distinct keys."""
    rest = [k for k in keys if not agree(case, k, base)]
    n_base = len(keys) - len(rest)
    rivals: dict[str, int] = {}
    while rest:
        counts = Counter(rest)
        centre = max(counts, key=lambda k: (counts[k], k))
        members = [k for k in rest if agree(case, k, centre)]      # the centre agrees with itself
        rivals[centre] = len(members)
        rest = [k for k in rest if not agree(case, k, centre)]
    return n_base, rivals


def _has_media(case: Any) -> bool:
    inputs = getattr(case, "inputs", None)
    return any(getattr(inputs, slot, None) is not None for slot in MEDIA_SLOTS)


def finish_reason_source(case: Any, host_assumed: bool) -> str:
    """``host_assumed`` | ``backend`` | ``token_count`` | ``heuristic`` — where truncation evidence
    comes from. ``token_count``: the host counted the output's tokens against the cap it generated
    under (reason-first Stage 0), a measurement like the backend's own."""
    if host_assumed:
        return "host_assumed"
    meta = getattr(case, "metadata", None) or {}
    if meta.get("finish_reason") not in ("stop", "length"):
        return "heuristic"
    return "token_count" if meta.get("finish_reason_source") == "token_count" else "backend"


def _unavailable(obs: "Observation | None", analyzer: str) -> "str | None":
    """Why *obs* cannot be read, or ``None``: then it exists and ran (callers narrow it with ``_ran``)."""
    if obs is None:
        return f"{analyzer} not in the plan or not executed"
    if obs.status != OK:
        return f"{analyzer} {obs.status}: {obs.error or ''}".strip()
    return None


def _ran(obs: "Observation | None") -> Observation:
    """*obs* after :func:`_unavailable` returned ``None`` for it."""
    return cast(Observation, obs)


def _h_field(obs: "Observation | None", analyzer: str, field: str, link: "str | None", kind: str,
             cid: str, provenance: str, answer_contract: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"analyzer": analyzer, "field": field, "label_link": link}
    why = _unavailable(obs, analyzer)
    if why is not None:
        return {**out, "state": UNTESTED, "reason": why}
    obs = _ran(obs)
    out["action_id"] = obs.action_id
    row = obs.per_case().get(cid)
    if row is None:
        return {**out, "state": UNTESTED, "reason": obs.missing.get(cid, "no per_case row")}
    if field not in row:
        return {**out, "state": UNTESTED, "reason": str(row.get("skipped") or f"{field} not reported")}
    value = row[field]
    out["value"] = value
    if kind == "truncation":
        out["provenance"] = provenance
        if provenance == "host_assumed":
            return {**out, "state": UNTESTED,
                    "reason": "finish_reason='stop' was set by the host for a short-answer task; "
                              "truncation was not measured"}
        return {**out, "state": FIRED if value else CLEAR}
    if kind == "class":
        if value == "no_answer" and not answer_contract:
            return {**out, "state": NOT_APPLICABLE,
                    "reason": "the task declares no answer tag or output contract, so 'no_answer' "
                              "only means none was found"}
        return {**out, "state": FIRED if value in _FIRING_CLASSES
                or (value == "no_answer" and answer_contract) else CLEAR}
    return {**out, "state": FIRED if value else CLEAR}


def _combine(fields: list[dict[str, Any]]) -> str:
    states = {f["state"] for f in fields}
    if FIRED in states:
        return FIRED
    if CLEAR in states:
        return CLEAR
    return UNTESTED


def _n_check(obs: "Observation | None", case: Any, needs_counterfactual: bool,
             common: "dict[str, float] | None" = None, answer_fn: "AnswerFn | None" = None,
             agree_fn: "AgreeFn | None" = None) -> dict[str, Any]:
    cid = str(case.id)
    if not _has_media(case):
        return {"state": NOT_APPLICABLE, "reason": "the case has no media to swap"}
    why = _unavailable(obs, "modality_ablation")
    if why is not None:
        return {"state": UNTESTED, "reason": why}
    obs = _ran(obs)
    out: dict[str, Any] = {"action_id": obs.action_id, "mode": (obs.params or {}).get("mode")}
    if out["mode"] != "swap":
        return {**out, "state": UNTESTED, "reason": f"modality_ablation ran mode={out['mode']!r}, not swap"}
    row = obs.per_case().get(cid)
    if row is None:
        return {**out, "state": UNTESTED, "reason": obs.missing.get(cid, "no media slot to swap")}
    out["base_answer"] = row.get("ablation_base_answer")
    if not str(out["base_answer"] or "").strip():
        return {**out, "state": UNTESTED, "reason": "empty baseline answer; the comparison is not reliable"}
    common = common or {}
    agree = agree_fn or exact_answer
    base_key = answer_fn(case, str(out["base_answer"])) if common and answer_fn else None
    hit = next((g for g in common if base_key and agree(case, base_key, g)), None)
    if hit is not None:
        out["common_answer"] = {"answer": base_key, "gold": hit, "share": common[hit]}
    slots = []
    for key in sorted(row):
        if not key.startswith("grounded_in_"):
            continue
        slot = key[len("grounded_in_"):]
        entry = {"slot": slot, "donor": row.get(f"ablation_{slot}_donor"),
                 "swapped_answer": row.get(f"ablation_{slot}_answer")}
        if row.get(f"ablation_{slot}_is_swap") is not True:
            entry.update(state=UNTESTED, reason="no case held different media; the slot was dropped, "
                                                "which is a different intervention")
            slots.append(entry)
            continue
        kind = row.get(f"ablation_{slot}_donor_kind") or "content"
        expected = row.get(f"ablation_{slot}_donor_expected")
        entry.update(donor_kind=kind, donor_expected=expected, answer_changed=bool(row[key]))
        if kind == "counterfactual":
            # the same question's gold on the donor media differs from the model's answer:
            # a correct answer there has to be different
            entry.update(state=FIRED if row[key] is False else CLEAR,
                         follows_donor=_norm_answer(str(entry["swapped_answer"] or "")) == expected)
        elif needs_counterfactual:
            entry.update(state=UNTESTED,
                         reason="no counterfactual donor in the partition (same question, different "
                                "media, gold different from the model's answer); on a few-answer task "
                                "an unchanged answer after a content-only swap may simply be correct")
        elif hit is not None:
            entry.update(state=UNTESTED,
                         reason=f"no counterfactual donor in the partition, and the model's answer is a "
                                f"common gold ({common[hit]:.1%} of DISCOVERY): an unchanged answer after a "
                                f"content-only swap may simply be correct")
        else:
            entry.update(state=FIRED if row[key] is False else CLEAR,
                         assumption="open-answer task: different media is assumed to change the answer")
        slots.append(entry)
    if not slots:
        unread = sorted(k[len("ablation_"):-len("_unreadable")] for k in row
                        if k.startswith("ablation_") and k.endswith("_unreadable") and row[k])
        return {**out, "state": UNTESTED,
                "reason": f"the output after the swap commits to no readable answer ({', '.join(unread)})"
                if unread else "no slot was ablated"}
    state = _combine(slots)
    if state == UNTESTED:
        out["reason"] = "; ".join(f"{s['slot']}: {s['reason']}" for s in slots)
    return {**out, "state": state, "slots": slots}


def _knockout(obs: "Observation | None", cid: str) -> dict[str, Any]:
    if obs is None:
        return {"state": UNTESTED, "reason": "attention_knockout not in the plan or not executed"}
    out: dict[str, Any] = {"action_id": obs.action_id, "status": obs.status,
                           "fidelity": (obs.fidelity or {}).get("status")}
    if obs.status != OK:
        return {**out, "state": UNTESTED, "reason": obs.error or obs.status}
    row = obs.per_case().get(cid)
    if row is None:
        return {**out, "state": UNTESTED, "reason": obs.missing.get(cid, "no per_case row")}
    return {**out, "state": "measured", **{k: row[k] for k in _KNOCKOUT_FIELDS if k in row}}


def _samples_vary(gen: dict[str, Any]) -> bool:
    try:
        temperature = float(gen.get("temperature") or 0.0)
    except (TypeError, ValueError):
        temperature = 0.0
    return bool(gen.get("do_sample")) or temperature > 0.0


def _u_sampling(obs: "Observation | None", case: Any, answer_fn: AnswerFn, agree_fn: AgreeFn) -> dict[str, Any]:
    """Fires when another answer was sampled more often than the Stage-0 answer (a tie stays clear).

    One differing sample is ordinary sampling noise at temperature 1.0, most of all on open answers;
    the signal is that the model's greedy answer is not what it usually says. Samples agreeing with
    the Stage-0 answer under *agree_fn* are that answer; the others are clustered the same way
    (:func:`_answer_clusters`), so nearby roundings neither split the base nor pile up as rivals.
    """
    why = _unavailable(obs, "self_consistency")
    if why is not None:
        return {"part": "sampling", "state": UNTESTED, "reason": why}
    obs = _ran(obs)
    cid = str(case.id)
    gen = (obs.params or {}).get("gen_kwargs") or {}
    out: dict[str, Any] = {"part": "sampling", "action_id": obs.action_id, "gen_kwargs": gen}
    if not _samples_vary(gen):
        return {**out, "state": UNTESTED, "reason": "greedy decoding (no temperature or do_sample in "
                "gen_kwargs): repeated samples are identical by construction"}
    samples = ((obs.per_case().get(cid) or {}).get("artifacts") or {}).get("samples")
    if not samples:
        return {**out, "state": UNTESTED, "reason": obs.missing.get(cid, "no samples kept for this case")}
    base = answer_fn(case, str(getattr(case, "observed", "") or ""))
    if base is None:
        return {**out, "state": UNTESTED, "reason": "the task has no categorical answer to compare"}
    if not base:
        return {**out, "state": UNTESTED, "reason": "the Stage-0 output commits to no readable answer"}
    answers = [answer_fn(case, str(s)) for s in samples]
    readable = [a for a in answers if a]
    out.update(base_answer=base, n_samples=len(answers), n_unreadable=len(answers) - len(readable),
               answers=dict(Counter(readable)))
    if not readable:
        return {**out, "state": UNTESTED, "reason": "no sample commits to a readable answer"}
    n_base, rivals = _answer_clusters(case, readable, base, agree_fn)
    out.update(agreement=round(n_base / len(readable), 4), rivals=rivals,
               base_is_modal=n_base >= max(rivals.values(), default=0))
    return {**out, "state": CLEAR if out["base_is_modal"] else FIRED}


def _outputs(obs: Observation) -> dict[str, dict[str, str]]:
    return ((obs.findings or {}).get("artifacts") or {}).get("outputs") or {}


def _u_reword(obs: "Observation | None", case: Any, answer_fn: AnswerFn, agree_fn: AgreeFn) -> dict[str, Any]:
    why = _unavailable(obs, "prompt_contrast (rewording)")
    if why is not None:
        return {"part": "reword", "state": UNTESTED, "reason": why}
    obs = _ran(obs)
    cid = str(case.id)
    outputs = _outputs(obs)
    out: dict[str, Any] = {"part": "reword", "action_id": obs.action_id}
    if cid not in (outputs.get("baseline") or {}):
        return {**out, "state": UNTESTED, "reason": obs.missing.get(cid, "case not re-asked")}
    base = answer_fn(case, outputs["baseline"][cid])
    if base is None:
        return {**out, "state": UNTESTED, "reason": "the task has no categorical answer to compare"}
    if not base:
        return {**out, "state": UNTESTED, "reason": "the re-asked question commits to no readable answer"}
    variants = {s: answer_fn(case, texts[cid]) for s, texts in outputs.items() if s != "baseline" and cid in texts}
    valid = {s: a for s, a in variants.items() if a}
    stage0 = answer_fn(case, str(getattr(case, "observed", "") or ""))
    out.update(base_answer=base, answers=valid, invalid_controls=sorted(s for s in variants if s not in valid),
               baseline_matches_stage0=bool(stage0 and agree_fn(case, stage0, base)))
    if not valid:
        return {**out, "state": UNTESTED,
                "reason": f"no wrapper gave a readable answer (invalid controls: {out['invalid_controls']})"}
    out["changed"] = sorted(s for s, a in valid.items() if not agree_fn(case, a, base))
    return {**out, "state": FIRED if out["changed"] else CLEAR}


def _u_check(sampling: "Observation | None", reword: "Observation | None", case: Any,
             answer_fn: AnswerFn, agree_fn: AgreeFn) -> dict[str, Any]:
    """U fires when either part fires; it is clear only when both parts ran and are clear."""
    if answer_fn(case, str(getattr(case, "observed", "") or "")) is None:
        why = "the task has no categorical answer to compare"
        return {"state": NOT_APPLICABLE, "reason": why,
                "parts": [{"part": part, "state": NOT_APPLICABLE, "reason": why} for part in ("sampling", "reword")]}
    parts = [_u_sampling(sampling, case, answer_fn, agree_fn), _u_reword(reword, case, answer_fn, agree_fn)]
    states = [p["state"] for p in parts]
    state = FIRED if FIRED in states else CLEAR if all(st == CLEAR for st in states) else UNTESTED
    out: dict[str, Any] = {"state": state, "parts": parts}
    if state == UNTESTED:
        out["reason"] = "; ".join(f"{p['part']}: {p['reason']}" for p in parts if p["state"] == UNTESTED)
    return out


def _s_threshold(obs: "Observation | None", case: Any, answer_fn: AnswerFn, agree_fn: AgreeFn) -> dict[str, Any]:
    """The answer under the changed decision criterion, against the re-asked baseline."""
    if obs is None:
        return {"state": UNTESTED, "reason": "threshold instruction not in the plan for this task"}
    why = _unavailable(obs, "prompt_contrast (threshold)")
    if why is not None:
        return {"state": UNTESTED, "reason": why}
    obs = _ran(obs)
    cid = str(case.id)
    outputs, scored = _outputs(obs), (obs.findings or {}).get("by_strategy") or {}
    variant = next((s for s in outputs if s != "baseline"), None)
    if variant is None or cid not in (outputs.get("baseline") or {}) or cid not in (outputs.get(variant) or {}):
        return {"state": UNTESTED, "reason": obs.missing.get(cid, "case not re-asked")}
    base, alt = answer_fn(case, outputs["baseline"][cid]), answer_fn(case, outputs[variant][cid])
    out: dict[str, Any] = {"action_id": obs.action_id, "strategy": variant, "base_answer": base, "answer": alt}
    if not base or not alt:
        return {**out, "state": UNTESTED, "reason": "an answer was unreadable or the task has no answer key"}
    before, after = (scored.get("baseline") or {}).get(cid), (scored.get(variant) or {}).get(cid)
    out.update(changed=not agree_fn(case, alt, base), fixed=before == 0.0 and after == 1.0,
               broken=before == 1.0 and after == 0.0)
    return {**out, "state": "measured"}


def _measured_row(obs: "Observation | None", cid: str, analyzer: str, keys: tuple[str, ...]) -> dict[str, Any]:
    why = _unavailable(obs, analyzer)
    if why is not None:
        return {"state": UNTESTED, "reason": why}
    obs = _ran(obs)
    row = obs.per_case().get(cid)
    if row is None:
        return {"state": UNTESTED, "action_id": obs.action_id, "reason": obs.missing.get(cid, "no per_case row")}
    return {"state": "measured", "action_id": obs.action_id, **{k: row[k] for k in keys if k in row}}


def _s_patchscope(obs: "Observation | None", cid: str) -> dict[str, Any]:
    out = _measured_row(obs, cid, "patchscope", _PATCHSCOPE_FIELDS)
    if out["state"] == "measured":
        obs = _ran(obs)
        out["target"] = (obs.params or {}).get("target")
        out["fidelity"] = (obs.fidelity or {}).get("status")
        # ranked first at some read layer before the last: formed, then not output
        out["target_first_before_last"] = float(out.get("ps_first_depth_frac", 1.0)) < 1.0
    return out


def triage_cases(cases: Any, observations: "Mapping[str, Observation | StepEvidence]", *,
                 host_assumed_finish: bool,
                 answer_contract: bool, n_needs_counterfactual: bool = False,
                 answer_fn: "AnswerFn | None" = None, agree_fn: "AgreeFn | None" = None,
                 stratum: str = "gold", common: "dict[str, float] | None" = None) -> list[dict[str, Any]]:
    """One record per case: label, stratum, every H/N/U check, routes, knockout and S readings.

    *observations* are keyed by plan step (``prompt_reword`` and
    ``prompt_threshold`` are the two ``prompt_contrast`` steps): one
    observation, or a :class:`StepEvidence` whose chunks each measured part of
    the sample (each case is read from the chunk that measured it).

    *n_needs_counterfactual* (few-answer tasks: yes/no, letters): a swap only
    tests N when its donor is a counterfactual — the same question's gold on that
    media differs from the model's answer — because a content-only swap there often leaves the
    correct answer unchanged. *common* (:func:`common_answers` of DISCOVERY) does the
    same per case elsewhere: a content-only swap does not test N on a case whose answer
    is a common gold.

    *answer_fn* ``(case, output) -> key`` reads the answer an output commits to
    (``""``: none; ``None``: the task has no categorical answer); default
    :func:`default_answer`. *agree_fn* ``(case, candidate, reference) -> bool`` says
    when two keys are one answer, the way the task grades (two numbers within its
    tolerance of each other); default :func:`exact_answer`, equal keys. Every
    answer comparison of the U and S checks and of the follow-up readings goes
    through it, so the tolerance belongs here, not in the key.

    *stratum* is the sampler's rule (``"gold"`` or ``"none"``): controls are matched within a record's
    stratum, so it must be the rule the sample was drawn with. Open-answer tasks draw with ``"none"``;
    a gold stratum there leaves almost no PASS case with a FAIL case's gold to serve as its control.
    """
    from evalrx.eval_agent.triage.sampler import STRATA

    answer, agree = answer_fn or default_answer, agree_fn or exact_answer
    stratum_of = STRATA[stratum]
    records = []
    for case in cases:
        cid = str(case.id)
        provenance = finish_reason_source(case, host_assumed_finish)
        h_fields = [
            _h_field(pick(observations, a, cid), a, f, link, kind, cid, provenance, answer_contract)
            for a, f, link, kind in H_FIELDS
        ]
        free = [f for f in h_fields if f["label_link"] is None]
        disagreements = []
        trunc = {f["analyzer"]: f for f in h_fields if f.get("provenance") and f["state"] in (FIRED, CLEAR)}
        if len(trunc) == 2 and len({f["state"] for f in trunc.values()}) == 2:
            disagreements.append({"fields": ["answer_extraction_audit.output_truncated",
                                             "termination_audit.looks_truncated"],
                                  "note": "the two truncation reads disagree; audit before relying on either"})
        h = {
            "state": _combine(h_fields),
            "state_label_free": _combine(free),
            "fired": [f"{f['analyzer']}.{f['field']}" for f in h_fields if f["state"] == FIRED],
            "untested": {f"{f['analyzer']}.{f['field']}": f.get("reason") for f in h_fields
                         if f["state"] == UNTESTED},
            "fields": h_fields,
            "disagreements": disagreements,
        }
        n = _n_check(pick(observations, "modality_ablation", cid), case, n_needs_counterfactual, common,
                     answer, agree)
        u = _u_check(pick(observations, "self_consistency", cid), pick(observations, "prompt_reword", cid),
                     case, answer, agree)
        label = getattr(getattr(case, "label", None), "value", None)
        checks = {"H": h["state"], "N": n["state"], "U": u["state"]}
        routes = [tag for tag, state in checks.items() if state == FIRED]
        missing = [tag for tag, state in checks.items() if state == UNTESTED]
        # every required check ran and none fired: a stable failure, or a stable control
        stable = not routes and not missing
        x_reasons = []
        if not routes:
            if stable:
                routes = ["S"] if label == "fail" else []
            else:
                why = {"H": None, "N": n.get("reason"), "U": u.get("reason")}
                x_reasons = [f"{tag} untested" + (f": {why[tag]}" if why[tag] else "") for tag in missing]
                routes = ["X"]
        records.append({
            "case_id": cid,
            "label": label,
            "stratum": stratum_of(case),
            "routes": routes,
            "stable": stable,
            "x_reasons": x_reasons,
            "H": h,
            "N": n,
            "U": u,
            "knockout": _knockout(pick(observations, "attention_knockout", cid), cid),
            "S_readings": {
                "threshold": _s_threshold(pick(observations, "prompt_threshold", cid), case, answer, agree),
                "embed_lens": _measured_row(pick(observations, "embed_lens", cid), cid, "embed_lens",
                                           _EMBED_FIELDS),
                "patchscope": _s_patchscope(pick(observations, "patchscope", cid), cid),
            },
        })
    return records


def _rate(records: list[dict[str, Any]], label: str, state_of: Any) -> dict[str, Any]:
    group = [r for r in records if r["label"] == label]
    tested = [r for r in group if state_of(r) in (FIRED, CLEAR)]
    fired = [r for r in tested if state_of(r) == FIRED]
    return {"n": len(group), "n_tested": len(tested), "n_fired": len(fired),
            "rate": round(len(fired) / len(tested), 4) if tested else None}


def _mean(values: list[float]) -> "float | None":
    return round(sum(values) / len(values), 4) if values else None


def _n_by_base_answer(records: list[dict[str, Any]], max_answers: int = 5) -> "dict[str, Any] | None":
    """N split by the unablated answer, for categorical answers only.

    Descriptive: shows which answers the tested N checks come from. Without
    counterfactual donors it is also the only guard against reading an
    unchanged answer the donor media would warrant anyway (on POPE, a random
    image usually lacks the asked-about object, so "No" stays correct).
    """
    tested = [r for r in records if r["N"]["state"] in (FIRED, CLEAR)]
    answers = sorted({_norm_answer(str(r["N"].get("base_answer") or "")) for r in tested})
    if not answers or len(answers) > max_answers:
        return None
    out: dict[str, Any] = {}
    for answer in answers:
        group = [r for r in tested if _norm_answer(str(r["N"].get("base_answer") or "")) == answer]
        out[answer] = {label: {"n_tested": sum(1 for r in group if r["label"] == label),
                               "n_fired": sum(1 for r in group if r["label"] == label and r["N"]["state"] == FIRED)}
                       for label in ("fail", "pass")}
    out["_note"] = ("unchanged-after-swap counts by the unablated answer; an unchanged answer that the "
                    "donor media would also warrant is not evidence of ignoring the media")
    return out


def _n_donors(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Which donor each case's swap got, and how often a counterfactual swap
    moved the answer to the donor's gold (the model followed the new media)."""
    out: dict[str, Any] = {}
    for label in ("fail", "pass"):
        group = [r for r in records if r["label"] == label]
        kinds = [(r["N"].get("slots") or [{}])[0] for r in group]
        cf = [s for s in kinds if s.get("donor_kind") == "counterfactual"]
        out[label] = {
            "n": len(group),
            "counterfactual": len(cf),
            "content": sum(1 for s in kinds if s.get("donor_kind") == "content"),
            "no_swap": sum(1 for s in kinds if not s.get("donor_kind")),
            "counterfactual_followed_donor": sum(1 for s in cf if s.get("follows_donor")),
        }
    return out


def _threshold_table(records: list[dict[str, Any]]) -> "dict[str, Any] | None":
    """Threshold-instruction outcomes by label and stratum (every measured case)."""
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for r in records:
        t = r["S_readings"]["threshold"]
        if t["state"] != "measured":
            continue
        g = groups.setdefault((str(r["label"]), str(r["stratum"])), {
            "label": r["label"], "stratum": r["stratum"], "n_measured": 0, "n_changed": 0,
            "n_fixed": 0, "n_broken": 0})
        g["n_measured"] += 1
        g["n_changed"] += int(bool(t["changed"]))
        g["n_fixed"] += int(bool(t["fixed"]))
        g["n_broken"] += int(bool(t["broken"]))
    if not groups:
        return None
    return {"groups": [groups[k] for k in sorted(groups)],
            "_note": ("the same cases re-asked with the instruction against re-asked unchanged; fixed = "
                      "wrong to right, broken = right to wrong. Fixing missed objects while breaking correct "
                      "negatives moves the decision criterion; it does not by itself explain the error")}


#: Who the S readings are summarised over: the S route, the other failures, and
#: the PASS cases on which every check ran clear (the controls).
_COHORTS: dict[str, Callable[[dict[str, Any]], bool]] = {
    "S": lambda r: r["label"] == "fail" and r["stable"],
    "fail_not_stable": lambda r: r["label"] == "fail" and not r["stable"],
    "stable_pass": lambda r: r["label"] == "pass" and r["stable"],
}


def _s_readings(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Embed-lens and Patchscope readings per cohort and stratum; descriptive only."""
    out: dict[str, Any] = {}
    for name, member in _COHORTS.items():
        for stratum in sorted({r["stratum"] for r in records if member(r)}):
            group = [r for r in records if member(r) and r["stratum"] == stratum]
            el = [r["S_readings"]["embed_lens"] for r in group
                  if r["S_readings"]["embed_lens"]["state"] == "measured"]
            ps = [r["S_readings"]["patchscope"] for r in group
                  if r["S_readings"]["patchscope"]["state"] == "measured"]
            read = [x for x in ps if "ps_media_query_hits" in x]
            out.setdefault(name, {})[stratum] = {
                "n": len(group),
                "embed_lens": {"n": len(el), "mean_query_sim": _mean(
                    [float(x["el_query_sim"]) for x in el if "el_query_sim" in x])},
                "patchscope": {
                    "n": len(ps),
                    "n_target_first_before_last": sum(1 for x in ps if x["target_first_before_last"]),
                    "mean_peak_prob": _mean([float(x["ps_peak_prob"]) for x in ps if "ps_peak_prob" in x]),
                    "mean_final_prob": _mean([float(x["ps_final_prob"]) for x in ps if "ps_final_prob" in x]),
                    "mean_late_drop": _mean([float(x["ps_late_drop"]) for x in ps if "ps_late_drop" in x]),
                    "n_media_query_read": len(read),
                    "n_media_query_hit": sum(1 for x in read if x["ps_media_query_hits"] > 0),
                },
            }
    out["_note"] = ("descriptive only, no test: el_query_sim = the case's own question word against the media "
                    "tokens; target_first_before_last = the patchscope target (the model's own answer) ranked first at "
                    "some layer before the last; media_query_hit = the question word decoded off some media token")
    return out


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-route FAIL/PASS rates on this sample, the S cohort and its descriptive readings.

    ``routing_signal = max(0, P(tag|FAIL) - P(tag|PASS))`` steers where the
    next actions go on THIS sample; it is not an explained share of failures
    and says nothing about causes. ``signal_ci95`` is the 95% interval of the
    unclipped difference: how sure this sample is that the difference is not
    zero, which the expansion rule reads. H uses only label-free fields here.
    """
    tags = {
        "H_label_free": lambda r: r["H"]["state_label_free"],
        "N": lambda r: r["N"]["state"],
        "U": lambda r: r["U"]["state"],
    }
    out: dict[str, Any] = {"n_cases": len(records)}
    for tag, state_of in tags.items():
        fail, pas = _rate(records, "fail", state_of), _rate(records, "pass", state_of)
        signal = (round(max(0.0, fail["rate"] - pas["rate"]), 4)
                  if fail["rate"] is not None and pas["rate"] is not None else None)
        out[tag] = {"fail": fail, "pass": pas, "routing_signal": signal,
                    "signal_ci95": newcombe_interval(fail["n_fired"], fail["n_tested"],
                                                       pas["n_fired"], pas["n_tested"])}
    out["H_any_audit_only"] = {
        label: _rate(records, label, lambda r: r["H"]["state"]) for label in ("fail", "pass")
    }
    out["N_by_base_answer"] = _n_by_base_answer(records)
    out["N_donors"] = _n_donors(records)
    out["U_parts"] = {
        part: {label: _rate(records, label, lambda r, i=i: r["U"]["parts"][i]["state"]) for label in ("fail", "pass")}
        for i, part in enumerate(("sampling", "reword"))
    }
    out["S"] = {"fail": sum(1 for r in records if r["routes"] == ["S"]),
                "stable_pass": sum(1 for r in records if r["label"] == "pass" and r["stable"])}
    out["X"] = {label: sum(1 for r in records if r["label"] == label and r["routes"] == ["X"])
                for label in ("fail", "pass")}
    out["S_threshold"] = _threshold_table(records)
    out["S_readings"] = _s_readings(records)
    ko: dict[str, Any] = {}
    for label in ("fail", "pass"):
        rows = [r["knockout"] for r in records if r["label"] == label and r["knockout"]["state"] == "measured"]
        ko[label] = {"n_measured": len(rows),
                     "mean_ko_delta_full": _mean([float(r["ko_delta_full"]) for r in rows if "ko_delta_full" in r]),
                     "mean_ko_delta_late": _mean([float(r["ko_delta_late"]) for r in rows if "ko_delta_late" in r])}
    ko["fidelity"] = sorted({str(r["knockout"].get("fidelity")) for r in records})
    ko["_note"] = "descriptive only: margin deltas of the model's own first answer token, no test, no mechanism claim"
    out["attention_knockout"] = ko
    return out


# -- follow-up readings ------------------------------------------------------------


def _numeric(row: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in row.items():
        if key == "sample_id" or key.startswith("_"):
            continue
        if isinstance(value, bool):
            out[key] = float(value)
        elif isinstance(value, (int, float)) and math.isfinite(float(value)):
            out[key] = float(value)
    return out


#: Words a strategy that asks for text before the answer must add over the re-asked
#: question before its answer counts as given after that text.
COMPLIANCE_WORDS = 5


def _contrast_values(obs: Observation, case: Any, answer_fn: AnswerFn, agree_fn: AgreeFn,
                     asks_for_text: bool = False) -> dict[str, float]:
    """``prompt_contrast``: per strategy, whether the answer moved off the re-asked
    question (by answer key, under the task's agreement rule) and whether that fixed
    or broke it (by the task's scorer).

    With *asks_for_text* (a strategy asking for a description before the answer)
    also how many words it added and whether that reached ``COMPLIANCE_WORDS``:
    an unchanged answer from a model that never described is not a stable error
    surviving description."""
    cid = str(case.id)
    outputs, scored = _outputs(obs), (obs.findings or {}).get("by_strategy") or {}
    if cid not in (outputs.get("baseline") or {}):
        return {}
    base = answer_fn(case, outputs["baseline"][cid])
    before = (scored.get("baseline") or {}).get(cid)
    out: dict[str, float] = {}
    for strategy, texts in outputs.items():
        if strategy == "baseline" or cid not in texts:
            continue
        alt = answer_fn(case, texts[cid])
        if base and alt:
            out[f"changed_{strategy}"] = float(not agree_fn(case, alt, base))
        if asks_for_text:
            extra = len(str(texts[cid]).split()) - len(str(outputs["baseline"][cid]).split())
            out[f"extra_words_{strategy}"] = float(extra)
            out[f"complied_{strategy}"] = float(extra >= COMPLIANCE_WORDS)
        after = (scored.get(strategy) or {}).get(cid)
        if before is not None and after is not None:
            out[f"fixed_{strategy}"] = float(before == 0.0 and after == 1.0)
            out[f"broken_{strategy}"] = float(before == 1.0 and after == 0.0)
    return out


def _pass_values(obs: Observation, changed: dict[str, float]) -> dict[str, float]:
    """``loop_contrast``: the share of the other pass counts at which the answer differs from
    the answer at the run's own count, over all of them, over those below it and over those
    above it. *changed* holds ``changed_p<n>`` per count whose answers were both readable
    (:func:`_contrast_values`); a count without one is left out of its share, and a share
    with no count behind it is not reported."""
    findings = obs.findings or {}
    base = findings.get("base_passes")
    counts = {name: int(n) for name, n in (findings.get("passes") or {}).items() if name != "baseline"}
    if base is None:
        return {}
    out: dict[str, float] = {}
    for field, keep in (("pass_flip_rate", lambda n: True), ("pass_flip_fewer", lambda n: n < base),
                        ("pass_flip_more", lambda n: n > base)):
        flags = [changed[f"changed_{name}"] for name, n in counts.items() if keep(n) and f"changed_{name}" in changed]
        if flags:
            out[field] = sum(flags) / len(flags)
    return out


def follow_up_values(evidence: StepEvidence, case: Any, answer_fn: "AnswerFn | None" = None,
                     agree_fn: "AgreeFn | None" = None) -> dict[str, Any]:
    """One case's numeric readings from a follow-up step, or why there are none."""
    cid = str(case.id)
    obs = evidence.for_case(cid)
    if obs is None:
        return {"state": UNTESTED, "reason": "not run on this case"}
    if obs.status != OK:
        return {"state": UNTESTED, "action_id": obs.action_id, "reason": f"{obs.status}: {obs.error or ''}".strip()}
    values = _numeric(obs.per_case().get(cid) or {})
    if evidence.step.analyzer == "prompt_contrast":
        values.update(_contrast_values(obs, case, answer_fn or default_answer, agree_fn or exact_answer,
                                       asks_for_text=evidence.step.min_output_tokens > 0))
    elif evidence.step.analyzer == "loop_contrast":
        # the same shape with pass counts for strategies: an answer moved off the run's own count
        moved = _contrast_values(obs, case, answer_fn or default_answer, agree_fn or exact_answer)
        values.update(moved)
        values.update(_pass_values(obs, moved))
    if not values:
        return {"state": UNTESTED, "action_id": obs.action_id, "reason": obs.missing.get(cid, "no per_case row")}
    return {"state": "measured", "action_id": obs.action_id, "values": values}


def follow_up_reading(evidence: StepEvidence, cases: Any, route_ids: "list[str]", control_ids: "list[str]",
                      answer_fn: "AnswerFn | None" = None, agree_fn: "AgreeFn | None" = None) -> dict[str, Any]:
    """Mean of every numeric per-case reading over the route's FAIL cases and their PASS controls.

    Descriptive, like the S readings: no test, and a field is listed even when
    one cohort has no value for it. ``n_by_field`` counts the cases behind each
    mean (an answer-change reading needs both answers readable).
    """
    by_id = {str(c.id): c for c in cases}
    rows = {cid: follow_up_values(evidence, by_id[cid], answer_fn, agree_fn) for cid in [*route_ids, *control_ids]}
    out: dict[str, Any] = {}
    for name, ids in (("route_fail", route_ids), ("controls", control_ids)):
        measured = [rows[cid]["values"] for cid in ids if rows[cid]["state"] == "measured"]
        fields = sorted({k for v in measured for k in v})
        out[name] = {"n": len(ids), "n_measured": len(measured),
                     "means": {f: _mean([v[f] for v in measured if f in v]) for f in fields},
                     "n_by_field": {f: sum(1 for v in measured if f in v) for f in fields},
                     "untested": dict(Counter(rows[cid]["reason"] for cid in ids
                                              if rows[cid]["state"] != "measured"))}
    return out
