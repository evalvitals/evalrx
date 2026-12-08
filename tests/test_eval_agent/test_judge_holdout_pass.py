"""The judge-driven run ends with one M4 pass on cases nothing in the run has read.

Every M4 the judge calls reads the explore split, the cases its hypotheses were mined
from. On tml-d24-varloop / BabyVision the pass-count contrast the explore half showed
(1 pass 21 right, 3 passes 29) reversed on the other half (36 against 29).
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from evalrx.analysis.stats_tools import StatsToolResult
from evalrx.core.capability import Capability
from evalrx.core.case import CaseBatch, FailureCase, Inputs, Label
from evalrx.eval_agent import (
    Hypothesis,
    HypothesisStatus,
    HypothesisTester,
    JudgePolicy,
    VLDiagnoseLoop,
)
from evalrx.eval_agent.loop.judge.policy import designated_analyzers
from evalrx.eval_agent.loop.judge.tools import ToolOutcome, ToolRegistry, ToolSpec
from evalrx.eval_agent.loop.stages import Stages
from evalrx.eval_agent.runlog.context import RunContext
from evalrx.eval_agent.stages.hypothesis_tester import HypothesisTestResult
from evalrx.eval_agent.stages.probe_agent import ProbeAgent
from evalrx.eval_agent.stages.protocol import ExperimentProtocol
from tests.conftest import FakeModel
from tests.test_eval_agent.holdout_support import hyp, report, signal


def _stats():
    contrast = StatsToolResult(tool="mcnemar_evalue", ok=True, effect=-0.2, ci=(-0.3, -0.1), reject=True,
                               config={"strategies": ["baseline", "p1"]}, summary="p1 vs baseline (paired)")
    return report(signal("coverage_verification_gap.n_unique"), signal("pass_lens.pl_margin_p3", -0.3),
                  signal("mm_shap.text_share"), contrast)


def _probes() -> dict:
    """Six probes ran; two of them carry strategy contrasts, each with its baseline."""
    plain = SimpleNamespace(findings={})
    return {"coverage_verification_gap": plain, "pass_lens": plain, "mm_shap": plain, "router_usage": plain,
            "loop_contrast": SimpleNamespace(findings={"by_strategy": {"baseline": {}, "p1": {}, "p5": {}}}),
            "modality_ablation": SimpleNamespace(findings={"by_strategy": {"baseline": {}, "without_image": {}}})}


def test_only_the_analyzers_the_tests_read_are_named_for_the_held_out_pass():
    names = designated_analyzers(HypothesisTester(), [
        hyp("coverage_verification_gap.n_unique"),
        hyp("p1"),                                    # a contrast: traced to the analyzer that ran it
        hyp(""),                                      # stated as not testable: asks for nothing
        hyp("pass_patching.pp_restore"),              # named, never measured: nothing to re-run
        hyp("coverage_verification_gap.n_unique"),    # once
    ], _stats(), _probes())
    assert names == ["coverage_verification_gap", "loop_contrast"]     # not modality_ablation: "baseline" names none


def test_a_hypothesis_from_before_the_field_is_traced_through_its_design():
    names = designated_analyzers(HypothesisTester(), [hyp(None, design="pass_lens.pl_margin_p3 LOWER on failing cases")],
                                 _stats(), _probes())
    assert names == ["pass_lens"]


class _Judge(FakeModel):
    def __init__(self, responses=()):
        super().__init__(capabilities={Capability.GENERATE})
        self._responses = iter(responses)

    def generate(self, inputs, **kwargs) -> str:
        return next(self._responses)


def _cases(n: int = 8) -> CaseBatch:
    return CaseBatch([FailureCase(id=f"c{i}", inputs=Inputs(prompt=f"q{i}"),
                                  label=Label.FAIL if i % 2 else Label.PASS) for i in range(n)])


def _result(h: Hypothesis, status: HypothesisStatus, routed: str = "") -> HypothesisTestResult:
    return HypothesisTestResult(hypothesis=h, status=status, test_name="signal_label_assoc", effect_size=0.4,
                                is_consistent_with_protocol=True, confidence=0.8, verdict="v",
                                evidence={"routed_by": routed} if routed else {})


def _run(tmp_path, monkeypatch, *, confirm_on_holdout, held_out_status=HypothesisStatus.INCONCLUSIVE,
         hypotheses=None, val_data=None, unmeasured=None, routed=("", ""), probe_agent=None, held_out=None):
    """One judge-driven run whose only tool files a supported hypothesis; the held-out pass is recorded.

    *held_out* stands in for the recorded pass; *probe_agent* is the run's M1.
    """
    hypotheses = [hyp("coverage_verification_gap.n_unique")] if hypotheses is None else hypotheses
    seen: dict = {}

    def registry(loop, state):
        def mine(board, params):
            state.all_hypotheses.extend(hypotheses)
            state.all_test_results.extend(_result(h, HypothesisStatus.SUPPORTED, routed[0]) for h in hypotheses)
            state.stats_report, state.probe_results = _stats(), _probes()
            seen["explore_ids"] = [c.id for c in state.data]
            return ToolOutcome(True, "mined")

        tools = ToolRegistry()
        tools.register(ToolSpec(name="test_hypothesis", description="mine", params_schema={}, handler=mine))
        tools.register(ToolSpec(name="stop", description="stop", params_schema={},
                                handler=lambda board, params: ToolOutcome(True, "stop")))
        return tools

    def recorded(self, hyps, target, names, timings, *, groups=None):
        seen.update(names=list(names), target_ids=[c.id for c in target], n=len(hyps),
                    budget=self.probe_agent.time_budget_sec, groups=groups)
        self.last_holdout = {"analyzers": list(names), "unmeasured": dict(unmeasured or {}), "family": None}
        return [_result(h, held_out_status, routed[1]) for h in hyps], ("partial" if unmeasured else "confirmed")

    monkeypatch.setattr(Stages, "test_on_holdout", held_out or recorded)
    judge = _Judge([json.dumps({"tool": "test_hypothesis", "params": {}, "rationale": "r"}),
                    json.dumps({"tool": "stop", "params": {"resolved": False, "reason": "done"}, "rationale": "r"})])
    ctx = RunContext(tmp_path / "run", verbose=False)
    loop = VLDiagnoseLoop(
        model=FakeModel(capabilities={Capability.GENERATE}),
        protocol=ExperimentProtocol(description="held-out pass", target_modalities=frozenset({"text"})),
        policy=JudgePolicy(judge, registry_factory=registry, confirm_on_holdout=confirm_on_holdout),
        probe_agent=probe_agent, confirm_split=0.5, confirm_split_seed=0, val_data=val_data, run_logger=ctx.logger)
    return loop, loop.run(_cases()), seen


def test_the_held_out_verdicts_are_the_runs_and_the_explore_ones_are_kept(tmp_path, monkeypatch):
    loop, report, seen = _run(tmp_path, monkeypatch, confirm_on_holdout=True)
    assert report.m4_holdout == "confirmed" and seen["names"] == ["coverage_verification_gap"]
    assert report.m4_holdout_detail == {"analyzers": ["coverage_verification_gap"], "unmeasured": {}, "family": None}
    assert seen["target_ids"] and not set(seen["target_ids"]) & set(seen["explore_ids"])
    assert len(seen["target_ids"]) + len(seen["explore_ids"]) == 8
    (final,), (explored,) = report.all_test_results, report.explore_test_results
    assert explored.status == HypothesisStatus.SUPPORTED and final.status == HypothesisStatus.INCONCLUSIVE
    assert final.evidence["explore_status"] == "supported"
    assert report.verified_hypotheses == [] and report.resolved is False     # supported on explore only
    assert seen["budget"] == 0 and loop.stages().probe_agent.time_budget_sec > 0    # no call budget in the pass; restored


def test_a_hypothesis_supported_on_the_held_out_cases_is_verified(tmp_path, monkeypatch):
    _, report, _ = _run(tmp_path, monkeypatch, confirm_on_holdout=True, held_out_status=HypothesisStatus.SUPPORTED)
    assert report.resolved is True and len(report.verified_hypotheses) == 1


def test_without_the_pass_the_report_is_the_explore_one(tmp_path, monkeypatch):
    _, report, seen = _run(tmp_path, monkeypatch, confirm_on_holdout=False)
    assert "names" not in seen and report.m4_holdout is None and report.explore_test_results == []
    assert report.resolved is True and report.all_test_results[0].status == HypothesisStatus.SUPPORTED


def test_several_analyzers_are_one_group_run_without_the_call_budget(tmp_path, monkeypatch):
    hypotheses = [hyp("coverage_verification_gap.n_unique"), hyp("pass_lens.pl_margin_p3"), hyp("p1")]
    loop, _, seen = _run(tmp_path, monkeypatch, confirm_on_holdout=True, hypotheses=hypotheses)
    assert seen["names"] == ["coverage_verification_gap", "pass_lens", "loop_contrast"] and seen["n"] == 3
    ((members, settings),) = seen["groups"]              # no analyzer was called twice: one group
    assert members == hypotheses and settings == {"coverage_verification_gap": {}, "pass_lens": {}, "loop_contrast": {}}
    assert seen["budget"] == 0 and loop.stages().probe_agent.time_budget_sec > 0


def test_an_analyzer_that_outlasts_the_call_budget_does_not_cost_the_next_one_its_held_out_run(tmp_path, monkeypatch):
    """expert_knockout on 256 Qwen3.6 cases takes 59 minutes, twice the budget of a probe call."""
    class Slow(FakeModel):
        def generate(self, inputs, **kwargs) -> str:
            time.sleep(0.05)
            return "Answer: 1"

    def both(agent) -> set:                  # a model of its own each time: answers are kept by model
        return set(agent.probe(Slow(capabilities={Capability.GENERATE}), _cases(2),
                               analyzers=["prompt_contrast", "termination_audit"]))

    pair = {"prompt_contrast", "termination_audit"}
    assert both(ProbeAgent(time_budget_sec=0.01, max_workers=1)) == {"prompt_contrast"}     # a judge's call skips the second

    def held_out(self, hyps, target, names, timings, *, groups=None):
        seen["ran"] = both(self.probe_agent)
        self.last_holdout = {"analyzers": list(names), "unmeasured": {}, "family": None}
        return [_result(h, HypothesisStatus.INCONCLUSIVE) for h in hyps], "confirmed"

    seen: dict = {}
    agent = ProbeAgent(time_budget_sec=0.01, max_workers=1)
    loop, report, _ = _run(tmp_path, monkeypatch, confirm_on_holdout=True, probe_agent=agent, held_out=held_out)
    assert seen["ran"] == pair and report.m4_holdout == "confirmed"
    assert loop.stages().probe_agent is agent and agent.time_budget_sec == 0.01          # the judge's budget is back


def test_the_call_budget_is_back_when_the_held_out_pass_raises(tmp_path, monkeypatch):
    agent = ProbeAgent(time_budget_sec=7.0)

    def held_out(self, hyps, target, names, timings, *, groups=None):
        raise RuntimeError("the model went away")

    with pytest.raises(RuntimeError, match="went away"):
        _run(tmp_path, monkeypatch, confirm_on_holdout=True, probe_agent=agent, held_out=held_out)
    assert agent.time_budget_sec == 7.0


def test_no_measured_evidence_means_no_pass_and_the_explore_verdicts_stand(tmp_path, monkeypatch):
    _, report, seen = _run(tmp_path, monkeypatch, confirm_on_holdout=True, hypotheses=[hyp("")])
    assert "names" not in seen and report.m4_holdout is None
    assert len(report.all_test_results) == 1 and report.explore_test_results == []


def test_an_external_validation_set_takes_the_pass_and_leaves_confirm_unread(tmp_path, monkeypatch):
    val = CaseBatch([FailureCase(id=f"v{i}", inputs=Inputs(prompt="q"), label=Label.FAIL if i % 2 else Label.PASS)
                     for i in range(4)])
    _, report, seen = _run(tmp_path, monkeypatch, confirm_on_holdout=True, val_data=val)
    assert seen["target_ids"] == ["v0", "v1", "v2", "v3"] and report.m4_holdout == "confirmed"


def test_a_pass_that_missed_an_analyzer_is_reported_partial_with_the_reason(tmp_path, monkeypatch):
    missing = {"h-1": "coverage_verification_gap gave no result (not run: the 1800s M1 time budget was spent)"}
    _loop, report, _seen = _run(tmp_path, monkeypatch, confirm_on_holdout=True, unmeasured=missing)
    assert report.m4_holdout == "partial" and report.m4_holdout_detail["unmeasured"] == missing
    off = _run(tmp_path / "off", monkeypatch, confirm_on_holdout=False)[1]
    assert off.m4_holdout is None and off.m4_holdout_detail == {}


def test_a_measured_hypothesis_with_no_held_out_result_makes_the_pass_partial(tmp_path, monkeypatch):
    """On tml-d24-varloop / CharXiv a hypothesis supported on ``pass_lens.pl_top1_flip_rate`` had
    no held-out result for it, and the pass was reported complete with nothing missing."""
    from evalrx.eval_agent.hypothesis import hypothesis_id

    h = hyp("coverage_verification_gap.n_unique")
    _loop, report, _seen = _run(tmp_path, monkeypatch, confirm_on_holdout=True, hypotheses=[h],
                                routed=("test_signal", "test_signal_unmet"))
    assert report.m4_holdout == "partial" and report.m4_holdout_detail["unmeasured"] == {
        hypothesis_id(h): "coverage_verification_gap.n_unique has no result on the held-out cases"}
    # never measured on the explore half either: the held-out pass lost nothing
    never = _run(tmp_path / "never", monkeypatch, confirm_on_holdout=True, hypotheses=[h],
                 routed=("test_signal_unmet", "test_signal_unmet"))[1]
    assert never.m4_holdout == "confirmed" and never.m4_holdout_detail["unmeasured"] == {}
    both = _run(tmp_path / "both", monkeypatch, confirm_on_holdout=True, hypotheses=[h],
                routed=("test_signal", "test_signal"))[1]
    assert both.m4_holdout == "confirmed" and both.m4_holdout_detail["unmeasured"] == {}

