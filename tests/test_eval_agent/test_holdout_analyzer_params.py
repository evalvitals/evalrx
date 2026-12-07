"""The held-out M4 pass runs an analyzer once for each set of arguments a hypothesis read.

On tml-d24-varloop / CharXiv the judge called ``pass_lens`` with
``target="prediction"``, tested a hypothesis on it, then called it with
``target="gold"`` and tested two more. The held-out pass re-ran ``pass_lens`` once,
with the arguments of the last call, so the first hypothesis would have been tested on
a measurement it was not stated about had its signal depended on the target.
"""
from __future__ import annotations

from types import SimpleNamespace

from evalrx.analysis.stats_agent import StatsAnalysisReport
from evalrx.analysis.stats_tools import StatsToolResult
from evalrx.core.case import CaseBatch, FailureCase, Inputs, Label
from evalrx.core.result import Result
from evalrx.eval_agent import (
    ExperimentProtocol,
    Hypothesis,
    HypothesisStatus,
    HypothesisTester,
    ProbeAgent,
    VLDiagnoseLoop,
)
from evalrx.eval_agent.loop.judge import tools as judge_tools
from evalrx.eval_agent.loop.judge.board import EvidenceBoard
from evalrx.eval_agent.loop.judge.policy import holdout_groups
from evalrx.eval_agent.loop.state import RunState
from evalrx.eval_agent.stages.hypothesis_tester import HypothesisTestResult
from tests.conftest import FakeModel

_PRED, _GOLD = {"target": "prediction"}, {"target": "gold"}


def _hyp(signal: "str | None", expected: str = "lower_on_failures") -> Hypothesis:
    return Hypothesis(statement=f"A claim about {signal}.", target_model="m", predicted_failure_mode="m",
                      test_design="d", test_signal=signal, expected_association=expected)


def _batch(n: int = 24) -> CaseBatch:
    return CaseBatch([FailureCase(id=f"c{i}", inputs=Inputs(prompt=f"q{i}"),
                                  label=Label.FAIL if i < n // 2 else Label.PASS) for i in range(n)])


# ── which hypotheses go together ────────────────────────────────────────────────────────


def _signal(name: str) -> StatsToolResult:
    return StatsToolResult(tool="signal_label_assoc", ok=True, effect=0.4, ci=(0.3, 0.5), reject=True,
                           config={"signal": name}, summary=f"signal '{name}' vs FAIL")


_STATS = StatsAnalysisReport(model_name="m", findings=[], severity="none", narrative="", raw_results={},
                             conclusion="c", stats_results=[_signal("pass_lens.pl_prob_p1"),
                                                            _signal("pass_lens.pl_top1_flip_rate"),
                                                            _signal("mm_shap.text_share")])
_PROBES = {"pass_lens": SimpleNamespace(findings={}), "mm_shap": SimpleNamespace(findings={})}


def _groups(hypotheses, params_of, latest=None):
    return holdout_groups(HypothesisTester(), hypotheses, _STATS, _PROBES,
                          {id(h): p for h, p in params_of}, latest or {})


def test_hypotheses_that_read_one_analyzer_under_two_sets_of_arguments_are_two_groups():
    flips, unstated, prob, share = (_hyp("pass_lens.pl_top1_flip_rate"), _hyp(""), _hyp("pass_lens.pl_prob_p1"),
                                    _hyp("mm_shap.text_share"))
    first, second = {"pass_lens": _PRED}, {"pass_lens": _GOLD, "mm_shap": {}}
    groups = _groups([flips, unstated, prob, share],
                     [(flips, first), (unstated, first), (prob, second), (share, second)])
    assert [[h.test_signal for h in members] for members, _ in groups] == [
        ["pass_lens.pl_top1_flip_rate", "", "mm_shap.text_share"], ["pass_lens.pl_prob_p1"]]
    # mm_shap was called one way only: its hypothesis joins the first group, and it is run once
    assert [settings for _, settings in groups] == [{"pass_lens": _PRED, "mm_shap": {}}, {"pass_lens": _GOLD}]


def test_one_way_of_calling_each_analyzer_is_one_group_and_only_the_named_analyzers_are_in_it():
    a, b = _hyp("pass_lens.pl_prob_p1"), _hyp("pass_lens.pl_top1_flip_rate")
    both = {"pass_lens": _GOLD, "mm_shap": {"n_coalitions": 16}}
    ((members, settings),) = _groups([a, b], [(a, both), (b, both)])
    assert members == [a, b] and settings == {"pass_lens": _GOLD}


def test_a_hypothesis_with_no_record_takes_the_latest_arguments():
    h = _hyp("pass_lens.pl_prob_p1")
    assert _groups([h], [], latest={"pass_lens": _GOLD}) == [([h], {"pass_lens": _GOLD})]
    assert _groups([h], []) == [([h], {"pass_lens": {}})]


# ── what the judge's tools record ───────────────────────────────────────────────────────


def test_each_hypothesis_keeps_the_arguments_its_evidence_was_measured_with(monkeypatch):
    import evalrx.probing as probing

    monkeypatch.setattr(probing, "build_probe", lambda name, args, overrides=None: None)
    monkeypatch.setattr(probing, "spec_for", lambda name: name)
    monkeypatch.setattr(probing, "availability",
                        lambda spec, model, data, overrides=None: SimpleNamespace(available=True, missing=[]))
    queue = [[_hyp("pass_lens.pl_top1_flip_rate")], [_hyp("pass_lens.pl_prob_p1")]]

    class _Stages:
        def probe(self, cycle, data, hypotheses, timings, analyzers=None, analyzer_params=None):
            return {n: SimpleNamespace(findings={}) for n in analyzers if n != "router_usage"}, []

        def analyze(self, *args, **kwargs):
            return _STATS

        def diagnose(self, *args, **kwargs):
            return SimpleNamespace(hypotheses=queue.pop(0))

        def test_hypotheses(self, cycle, hypotheses, stats_report, data, timings):
            return [HypothesisTestResult(hypothesis=h, status=HypothesisStatus.SUPPORTED, test_name="t",
                                         effect_size=0.4, is_consistent_with_protocol=True, confidence=0.8,
                                         verdict="v", evidence={}) for h in hypotheses]

    state = RunState(original_data=_batch(), data=_batch(), stages=_Stages())
    loop = SimpleNamespace(model=FakeModel(), probe_agent=None, store=SimpleNamespace(add_hypothesis=lambda h: None))
    board = EvidenceBoard()

    def call(tool, params=None):
        outcome = getattr(judge_tools, tool)(loop, state)(board, params or {})
        assert outcome.ok, outcome.summary

    call("_run_probe", {"probes": [{"name": "pass_lens", "params": _PRED}, {"name": "mm_shap"},
                                   {"name": "router_usage", "params": {"layer": 3}}]})
    assert state.probe_params == {"pass_lens": _PRED, "mm_shap": {}}          # no result, no record
    call("_run_stats")
    call("_propose_hypotheses")
    call("_test_hypothesis")
    call("_run_probe", {"name": "pass_lens", "params": _GOLD})
    call("_run_stats")
    call("_propose_hypotheses")
    first, second = state.all_hypotheses
    assert state.hypothesis_params[id(first)] == {"pass_lens": _PRED, "mm_shap": {}}
    assert state.hypothesis_params[id(second)] == {"pass_lens": _GOLD, "mm_shap": {}}
    assert state.hypothesis_reports[id(first)] is _STATS and state.hypothesis_reports[id(second)] is _STATS
    groups = holdout_groups(HypothesisTester(), state.all_hypotheses, state.stats_report, state.probe_results,
                            state.hypothesis_params, state.probe_params)
    assert [settings for _, settings in groups] == [{"pass_lens": _PRED}, {"pass_lens": _GOLD}]


# ── the pass itself ─────────────────────────────────────────────────────────────────────


class _Probe(ProbeAgent):
    """``pass_lens.pl_prob_p1`` is higher on failures for the model's own answer, lower for the gold one."""

    def __init__(self, missing=()):
        super().__init__()
        self.missing, self.calls = set(missing), []

    def probe(self, model, data, **kw):
        params = kw.get("analyzer_params") or {}
        self.calls.append((list(kw["analyzers"]), params, kw.get("exact")))
        results = {}
        for name in kw["analyzers"]:
            target = (params.get(name) or {}).get("target", "prediction")
            if (name, target) in self.missing:
                self._failed_analyzers[name] = "not run: the 1800s M1 time budget was spent"
                continue
            low_on_fail = name == "pass_lens" and target == "gold"
            rows = [{"sample_id": c.id, "pl_prob_p1" if name == "pass_lens" else "text_share":
                     (0.1 if (c.label == Label.FAIL) == low_on_fail else 0.9) + 0.001 * i}
                    for i, c in enumerate(data)]
            results[name] = Result(analyzer=name, model="fake", cases=data, findings={"per_case": rows})
        return results


def _stages(probe):
    loop = VLDiagnoseLoop(model=FakeModel(), protocol=ExperimentProtocol(description="held-out pass"),
                          probe_agent=probe, hypothesis_tester=HypothesisTester())
    return loop.stages()


def _two_groups():
    own = _hyp("pass_lens.pl_prob_p1", "higher_on_failures")
    share = _hyp("mm_shap.text_share", "higher_on_failures")
    gold = _hyp("pass_lens.pl_prob_p1", "lower_on_failures")
    return [own, share, gold], [([own, share], {"pass_lens": _PRED, "mm_shap": {}}), ([gold], {"pass_lens": _GOLD})]


def test_an_analyzer_called_two_ways_is_run_twice_and_each_hypothesis_reads_its_own_run():
    probe = _Probe()
    stages = _stages(probe)
    hypotheses, groups = _two_groups()
    results, status = stages.test_on_holdout(hypotheses, _batch(), [], {}, groups=groups)
    assert status == "confirmed"
    # the second call runs only what the first did not: mm_shap is not repeated
    assert probe.calls == [(["pass_lens", "mm_shap"], {"pass_lens": _PRED}, True),
                           (["pass_lens"], {"pass_lens": _GOLD}, True)]
    own, share, gold = results
    assert [r.hypothesis for r in results] == hypotheses
    assert own.status == share.status == gold.status == HypothesisStatus.SUPPORTED
    assert own.effect_size > 0 > gold.effect_size                    # one signal name, two measurements
    assert own.evidence["analyzer_params"] == {"pass_lens": _PRED}
    assert gold.evidence["analyzer_params"] == {"pass_lens": _GOLD}
    assert share.evidence["analyzer_params"] == {"mm_shap": {}}
    assert all(r.evidence["split"] == "confirm_holdout" for r in results)
    detail = stages.last_holdout
    assert detail["analyzers"] == ["pass_lens", "mm_shap"] and detail["not_rerun"] == {}
    assert detail["runs"] == [{"analyzer": "pass_lens", "params": _PRED}, {"analyzer": "mm_shap", "params": {}},
                              {"analyzer": "pass_lens", "params": _GOLD}]
    assert detail["family"]["n_tested"] == 3                         # one correction over both groups
    assert own.evidence["fdr"]["n_tested"] == gold.evidence["fdr"]["n_tested"] == 3


def test_run_once_with_the_last_arguments_the_first_hypothesis_fails_on_the_wrong_measurement():
    """What the pass did before: every hypothesis in one group, under the arguments of the last call."""
    hypotheses, _groups_ = _two_groups()
    stages = _stages(_Probe())
    own, _share, gold = stages.test_on_holdout(
        hypotheses, _batch(), [], {}, groups=[(hypotheses, {"pass_lens": _GOLD, "mm_shap": {}})])[0]
    assert gold.status == HypothesisStatus.SUPPORTED and own.status == HypothesisStatus.REFUTED


def test_a_missing_run_leaves_only_its_own_hypotheses_unmeasured():
    stages = _stages(_Probe(missing={("pass_lens", "gold")}))
    hypotheses, groups = _two_groups()
    (own, share, gold), status = stages.test_on_holdout(hypotheses, _batch(), [], {}, groups=groups)
    assert status == "partial"
    assert stages.last_holdout["not_rerun"] == {
        "pass_lens": 'with {"target": "gold"}: not run: the 1800s M1 time budget was spent'}
    assert own.status == share.status == HypothesisStatus.SUPPORTED and "not_rerun" not in own.evidence
    assert gold.status == HypothesisStatus.INCONCLUSIVE and gold.evidence["routed_by"] == "test_signal_unmet"
    assert "pass_lens gave no result" in gold.verdict and "not unreplicated" in gold.verdict
    assert stages.last_holdout["family"]["n_tested"] == 2


def test_no_run_answering_is_a_failed_pass():
    stages = _stages(_Probe(missing={("pass_lens", "gold")}))
    gold = _hyp("pass_lens.pl_prob_p1")
    assert stages.test_on_holdout([gold], _batch(), [], {}, groups=[([gold], {"pass_lens": _GOLD})]) == ([], "failed")
    assert stages.last_holdout["not_rerun"] == {"pass_lens": "not run: the 1800s M1 time budget was spent"}


def test_one_group_is_the_pass_as_it_was_with_the_arguments_made_explicit():
    probe = _Probe()
    stages = _stages(probe)
    gold = _hyp("pass_lens.pl_prob_p1")
    (result,), status = stages.test_on_holdout([gold], _batch(), [], {}, groups=[([gold], {"pass_lens": _GOLD})])
    assert status == "confirmed" and result.status == HypothesisStatus.SUPPORTED
    assert probe.calls == [(["pass_lens"], {"pass_lens": _GOLD}, True)]
    family = stages.last_holdout["family"]
    assert family["n_tested"] == 1 and family["n_results"] >= 1
