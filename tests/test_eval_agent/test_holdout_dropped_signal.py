"""The held-out M4 pass re-measures a signal a later M2 report left out.

M2 tests its highest-ranked signals up to a cap (16 in a benchmark run). On
tml-d24-varloop / CharXiv the first report, over ``loop_contrast`` and ``pass_lens``,
tested ``pass_lens.pl_top1_flip_rate`` and a hypothesis was supported on it; the second,
over four analyzers, left that signal out. The held-out pass asked the second report
which analyzers the hypotheses read, did not re-run ``pass_lens``, and reported itself
complete.
"""
from __future__ import annotations

from types import SimpleNamespace

from evalrx.analysis.stats_tools import StatsToolResult
from evalrx.core.case import Label
from evalrx.core.result import Result
from evalrx.eval_agent import HypothesisStatus, HypothesisTester, ProbeAgent
from evalrx.eval_agent.loop.judge.policy import designated_analyzers, holdout_groups
from tests.test_eval_agent.holdout_support import batch, hyp, report, signal, stages_of

_PRED = {"target": "prediction"}


_CONTRAST = StatsToolResult(tool="mcnemar_evalue", ok=True, effect=-0.2, ci=(-0.3, -0.1), reject=True,
                            config={"strategies": ["baseline", "p1"]}, summary="p1 vs baseline (paired)")
_FIRST = report(signal("pass_lens.pl_top1_flip_rate"), _CONTRAST)
_LAST = report(signal("pass_lens.pl_margin_p3"), signal("causal_trace.ct_media_effect"))
_PROBES = {"pass_lens": SimpleNamespace(findings={}), "causal_trace": SimpleNamespace(findings={}),
           "loop_contrast": SimpleNamespace(findings={"by_strategy": {"baseline": {}, "p1": {}}})}


def test_what_a_test_read_is_asked_of_the_report_it_was_tested_on():
    flips, contrast, media = hyp("pass_lens.pl_top1_flip_rate", "higher_on_failures"), hyp("p1", "higher_on_failures"), hyp("causal_trace.ct_media_effect", "higher_on_failures")
    params = {"pass_lens": _PRED, "causal_trace": _PRED, "loop_contrast": {}}
    ((members, settings),) = holdout_groups(
        HypothesisTester(), [flips, contrast, media], _LAST, _PROBES,
        {id(flips): (_FIRST, params), id(contrast): (_FIRST, params), id(media): (_LAST, params)}, params)
    assert members == [flips, contrast, media]
    assert settings == {"pass_lens": _PRED, "loop_contrast": {}, "causal_trace": _PRED}
    # what the pass did before: the run's last report names neither of the first two
    assert designated_analyzers(HypothesisTester(), [flips, contrast, media], _LAST, _PROBES) == ["causal_trace"]


def test_the_last_report_is_asked_for_a_hypothesis_its_own_report_says_nothing_about():
    tester = HypothesisTester()
    late = hyp("causal_trace.ct_media_effect", "higher_on_failures")       # named before causal_trace had run, never tested again
    assert holdout_groups(tester, [late], _LAST, _PROBES, {id(late): (_FIRST, {"pass_lens": _PRED})},
                          {"causal_trace": _PRED}) == [([late], {"causal_trace": _PRED})]
    # and for one with no record at all
    assert holdout_groups(tester, [late], _LAST, _PROBES, {}, {"causal_trace": _PRED}) == [
        ([late], {"causal_trace": _PRED})]


# ── the held-out M2 tests the named signal whatever its rank ────────────────────────────


class _Probe(ProbeAgent):
    """Two signals: a wide one that ranks first, and the named one, higher on failures."""

    def probe(self, model, data, **kw):
        rows = [{"sample_id": c.id, "pl_a_wide": float(i % 7) * 3.0,
                 "pl_top1_flip_rate": (0.30 if c.label == Label.FAIL else 0.05) + 0.001 * i}
                for i, c in enumerate(data)]
        return {"pass_lens": Result(analyzer="pass_lens", model="fake", cases=data, findings={"per_case": rows})}


def _stages(cap: "int | None"):
    capped = stages_of(_Probe())
    capped.stats_agent._max_signal_tools = cap
    return capped


def _tested(report_or_results) -> "set[str]":
    return {str((r.config or {}).get("signal")) for r in report_or_results if r.tool == "signal_label_assoc"}


def test_the_cap_alone_would_leave_the_named_signal_out():
    stages = _stages(1)
    data = batch()
    results = _Probe().probe(None, data)
    capped = stages.stats_agent.analyze(results, model_name="m", data=data, extra_figures=[], confirmatory=True)
    assert _tested(capped.stats_results) == {"pass_lens.pl_a_wide"}
    # a required signal is tested beside the ones the cap keeps, by its full name or its bare one
    for name in ("pass_lens.pl_top1_flip_rate", "PL_TOP1_FLIP_RATE"):
        named = stages.stats_agent.analyze(results, model_name="m", data=data, extra_figures=[], confirmatory=True,
                                           required_signals=[name])
        assert _tested(named.stats_results) == {"pass_lens.pl_a_wide", "pass_lens.pl_top1_flip_rate"}
    unknown = stages.stats_agent.analyze(results, model_name="m", data=data, extra_figures=[], confirmatory=True,
                                         required_signals=["pass_lens.pl_never_measured"])
    assert _tested(unknown.stats_results) == {"pass_lens.pl_a_wide"}


def test_the_held_out_pass_tests_the_signal_a_hypothesis_names_whatever_its_rank():
    h = hyp("pass_lens.pl_top1_flip_rate", "higher_on_failures")
    # with the arguments named (the judge route) and with the analyzers pinned by name (the fixed one)
    for names, groups in (([], [([h], {"pass_lens": _PRED})]), (["pass_lens"], None)):
        stages = _stages(1)
        (result,), status = stages.test_on_holdout([h], batch(), names, {}, groups=groups)
        assert status == "confirmed" and result.status == HypothesisStatus.SUPPORTED
        assert result.evidence["routed_by"] == "test_signal"
        assert stages.stats_agent._max_signal_tools == 1             # the cap is the agent's own, untouched
        assert stages.last_holdout["family"]["n_tested"] == 1        # the named result, not every signal
        assert ("runs" in stages.last_holdout) == bool(groups)
        assert ("analyzer_params" in result.evidence) == bool(groups)
