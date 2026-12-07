"""The held-out M4 pass corrects over what the hypotheses name, and says when it is incomplete.

Two things the judge-driven runs on TML-d24-varloop showed. On babyvision_choice the
held-out pass corrected 21 results for 8 hypotheses that named 6 of them: every other
signal of the re-run analyzers sat in the family. On charxiv_rq the pass ran out of
time before ``expert_knockout``, four hypotheses were left unmeasured on the held-out
cases, and the run still reported ``m4_holdout: "confirmed"``.
"""
from __future__ import annotations

from evalrx.analysis.stats_agent import StatsAnalysisReport
from evalrx.analysis.stats_tools import StatsToolResult, fdr_correct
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
from evalrx.eval_agent.loop.stages import correct_over_designated
from evalrx.eval_agent.runlog.entries import diagnose_report_entry
from tests.conftest import FakeModel


def _signal(name: str, effect: float, p: float) -> StatsToolResult:
    return StatsToolResult(tool="signal_label_assoc", ok=True, effect=effect, ci=(effect - 0.1, effect + 0.1),
                           reject=True, p_value=p, config={"signal": name}, correction_family="bh",
                           analysis_key=f"signal_label_assoc:{name}", summary=f"signal '{name}' vs FAIL")


def _report() -> StatsAnalysisReport:
    """One signal at p = 0.02 among nine with nothing in them, corrected over all ten."""
    results = [_signal("pass_lens.pl_margin_p3", -0.3, 0.02)]
    results += [_signal(f"pass_lens.other_{i}", 0.2, 0.5 + 0.04 * i) for i in range(9)]
    return StatsAnalysisReport(model_name="m", findings=[], severity="none", narrative="", raw_results={},
                               conclusion="c", stats_results=results, corrected_rejections=fdr_correct(results),
                               evidence_chain=["FDR (BH) survivors: none"])


def _hyp(signal: "str | None", expected: str = "lower_on_failures") -> Hypothesis:
    return Hypothesis(statement="Failures are near-ties at the last pass.", target_model="m",
                      predicted_failure_mode="verification_failure", test_design="the margin, LOWER on failures",
                      test_signal=signal, expected_association=expected)


def _batch(n: int = 4) -> CaseBatch:
    return CaseBatch([FailureCase(id=f"c{i}", inputs=Inputs(prompt=f"q{i}"),
                                  label=Label.FAIL if i < n // 2 else Label.PASS) for i in range(n)])


# ── the correction family ───────────────────────────────────────────────────────────────


def test_the_family_is_the_results_the_hypotheses_name():
    report, tester = _report(), HypothesisTester()
    h = _hyp("pass_lens.pl_margin_p3")
    named = report.stats_results[0]
    assert not named.fdr_corrected                                   # 0.02 > 0.05 / 10
    assert tester.test([h], report, _batch())[0].status == HypothesisStatus.INCONCLUSIVE

    corrected = correct_over_designated(tester, [([h], report)])
    assert corrected is report.corrected_rejections
    assert corrected["family"] == "designated" and corrected["n_tested"] == 1 and corrected["n_results"] == 10
    assert corrected["rejected_result_keys"] == ["signal_label_assoc:pass_lens.pl_margin_p3"]
    assert corrected["all_results"]["n_tested"] == 10 and corrected["all_results"]["rejected_result_keys"] == []
    assert named.fdr_corrected and named.correction_method == "BH"
    tr = tester.test([h], report, _batch())[0]
    assert tr.status == HypothesisStatus.SUPPORTED and tr.evidence["fdr"]["n_tested"] == 1
    assert report.evidence_chain == [
        "FDR (BH, over the 1 result(s) the hypotheses' tests name, of 10) survivors: "
        "signal_label_assoc:pass_lens.pl_margin_p3"]


def test_the_results_outside_the_family_keep_the_all_results_verdict():
    report = _report()
    correct_over_designated(HypothesisTester(), [([_hyp("pass_lens.pl_margin_p3")], report)])
    assert all(r.correction_method == "BH" and not r.fdr_corrected for r in report.stats_results[1:])


def test_two_hypotheses_on_one_signal_count_once_and_each_named_signal_counts():
    report, tester = _report(), HypothesisTester()
    hyps = [_hyp("pass_lens.pl_margin_p3"), _hyp("pass_lens.pl_margin_p3"), _hyp("pass_lens.other_0", "higher_on_failures")]
    assert [r.config["signal"] for r in tester.designated_results(hyps, report.stats_results)] == [
        "pass_lens.pl_margin_p3", "pass_lens.other_0"]
    assert correct_over_designated(tester, [(hyps, report)])["n_tested"] == 2
    assert report.stats_results[0].fdr_corrected                     # 0.02 <= 0.05 * 1 / 2


def test_nothing_is_changed_when_no_hypothesis_names_a_measured_result():
    report = _report()
    before = report.corrected_rejections
    for hyps in ([_hyp("")], [_hyp("pass_patching.pp_restore")], []):
        assert correct_over_designated(HypothesisTester(), [(hyps, report)]) is None
    assert report.corrected_rejections is before and "family" not in before

    class _Other:                                                    # a tester that cannot say what it reads
        pass

    assert correct_over_designated(_Other(), [([_hyp("pass_lens.pl_margin_p3")], report)]) is None


# ── the pass itself ─────────────────────────────────────────────────────────────────────


class _Probe(ProbeAgent):
    """``pass_lens`` answers with one signal that marks the failures and six that do not; ``expert_knockout`` does not answer."""

    def __init__(self, missing=("expert_knockout",)):
        super().__init__()
        self.missing, self.pinned = tuple(missing), None

    def probe(self, model, data, **kw):
        self.pinned = list(kw.get("analyzers") or [])
        rows = []
        for i, case in enumerate(data):
            row = {"sample_id": case.id, "pl_margin_p3": 0.1 if case.label == Label.FAIL else 0.9}
            row.update({f"other_{k}": float((i * (k + 3)) % 5) for k in range(6)})
            rows.append(row)
        results = {"pass_lens": Result(analyzer="pass_lens", model="fake", cases=data, findings={"per_case": rows})}
        if "expert_knockout" not in self.missing:
            results["expert_knockout"] = Result(
                analyzer="expert_knockout", model="fake", cases=data,
                findings={"per_case": [{"sample_id": c.id, "ek_off_text": float(i % 3)} for i, c in enumerate(data)]})
        for name in self.missing:
            self._failed_analyzers[name] = "not run: the 3600s M1 time budget was spent"
        return results


def _stages(probe):
    loop = VLDiagnoseLoop(model=FakeModel(), protocol=ExperimentProtocol(description="held-out pass"),
                          probe_agent=probe, hypothesis_tester=HypothesisTester())
    return loop.stages()


_HYPS = [_hyp("pass_lens.pl_margin_p3"), _hyp("expert_knockout.ek_off_text")]


def test_a_pinned_analyzer_without_a_result_makes_the_pass_partial():
    probe = _Probe()
    stages = _stages(probe)
    results, status = stages.test_on_holdout(_HYPS, _batch(24), ["pass_lens", "expert_knockout"], {})
    assert status == "partial" and probe.pinned == ["pass_lens", "expert_knockout"]
    assert stages.last_holdout["analyzers"] == ["pass_lens", "expert_knockout"]
    assert stages.last_holdout["not_rerun"] == {"expert_knockout": "not run: the 3600s M1 time budget was spent"}
    margin, knockout = results
    assert margin.evidence["routed_by"] == "test_signal" and "not_rerun" not in margin.evidence
    assert knockout.status == HypothesisStatus.INCONCLUSIVE and knockout.evidence["routed_by"] == "test_signal_unmet"
    assert knockout.evidence["not_rerun"] == stages.last_holdout["not_rerun"]
    assert "expert_knockout gave no result" in knockout.verdict and "not unreplicated" in knockout.verdict
    assert knockout.evidence["split"] == "confirm_holdout"


def test_the_pass_corrects_over_the_named_signal_only():
    stages = _stages(_Probe())
    results, _status = stages.test_on_holdout(_HYPS, _batch(24), ["pass_lens", "expert_knockout"], {})
    family = stages.last_holdout["family"]
    assert family["n_tested"] == 1 and family["n_results"] > 1       # seven signals measured, one named
    assert results[0].evidence["fdr"]["family"] == "designated"
    assert results[0].status == HypothesisStatus.SUPPORTED


def test_every_pinned_analyzer_answering_is_confirmed():
    stages = _stages(_Probe(missing=()))
    _results, status = stages.test_on_holdout(_HYPS, _batch(24), ["pass_lens", "expert_knockout"], {})
    assert status == "confirmed" and stages.last_holdout["not_rerun"] == {}
    assert stages.last_holdout["family"]["n_tested"] == 2


def test_the_run_log_entry_carries_the_status_and_what_was_not_rerun():
    from evalrx.eval_agent.loop.report import AutoDiagnoseReport

    detail = {"analyzers": ["pass_lens", "expert_knockout"], "not_rerun": {"expert_knockout": "out of time"},
              "family": {"n_tested": 1, "n_results": 7}}
    entry = diagnose_report_entry(AutoDiagnoseReport(cycles=1, m4_holdout="partial", m4_holdout_detail=detail), [], None)
    assert entry["m4_holdout"] == "partial" and entry["m4_holdout_detail"] == detail
    assert "m4_holdout" not in diagnose_report_entry(AutoDiagnoseReport(cycles=1), [], None)
