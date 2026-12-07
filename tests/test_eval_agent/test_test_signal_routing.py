"""M4 judges a hypothesis on the one signal M3 named, and the critic's ruling counts.

Three things a judge-driven run on tml-d24-varloop / CharXiv got wrong: a design
with no signal was routed by the word "next" to ``expert_knockout.ek_next_text``; a
design's subgroup filter decided a hypothesis because it had the largest effect; and
three hypotheses the M3 critic had rejected as confounded closed the run as resolved.
"""
from __future__ import annotations

import json

from evalrx.analysis.stats_agent import StatsAnalysisReport
from evalrx.analysis.stats_tools import StatsToolResult
from evalrx.core.case import CaseBatch, FailureCase, Inputs, Label
from evalrx.eval_agent import DiagnosisAgent, Hypothesis, HypothesisStatus, HypothesisTester
from evalrx.eval_agent.hypothesis import hypothesis_from_dict, hypothesis_to_dict
from evalrx.eval_agent.loop.judge.board import EvidenceBoard
from evalrx.eval_agent.loop.judge.tools import _board_entry
from evalrx.eval_agent.stages.diagnosis import (
    HypothesisDraft,
    Proposal,
    _test_signal_problems,
    _to_hypothesis,
)
from evalrx.eval_agent.stages.hypothesis_tester import measured_identifiers, normalise_test_signal


def _batch() -> CaseBatch:
    return CaseBatch([FailureCase(id=f"c{i}", inputs=Inputs(prompt=f"q{i}"),
                                  label=Label.FAIL if i < 2 else Label.PASS) for i in range(4)])


def _signal(name: str, effect: float, reject: bool = True) -> StatsToolResult:
    ci = (effect - 0.1, effect + 0.1) if reject else (-0.4, 0.4)
    return StatsToolResult(tool="signal_label_assoc", ok=True, effect=effect, ci=ci, reject=reject,
                           config={"signal": name}, summary=f"signal '{name}' vs FAIL")


def _report(*results: StatsToolResult) -> StatsAnalysisReport:
    return StatsAnalysisReport(model_name="m", findings=[], severity="none", narrative="",
                               raw_results={}, conclusion="c", stats_results=list(results))


#: the margin is what the claim is about; the output length is cited as a subgroup filter
_LOOP = _report(
    _signal("pass_lens.pl_margin_p3", -0.10, reject=False),
    _signal("answer_extraction_audit.output_chars", 0.37),
    _signal("expert_knockout.ek_next_text", -0.33),
    StatsToolResult(tool="mcnemar_evalue", ok=True, effect=-0.2, ci=(-0.3, -0.1), reject=True,
                    e_value=40.0, config={"strategies": ["baseline", "without_image"]},
                    summary="without_image vs baseline (paired)"),
)


def _hyp(design: str, signal: "str | None", expected: str = "", critic: "str | None" = None) -> Hypothesis:
    meta = {"critic": critic, "critic_reason": "failing cases start with a smaller margin"} if critic else {}
    return Hypothesis(statement="The looped block has not settled on an answer by its last pass.",
                      target_model="m", predicted_failure_mode="unsettled_iteration", test_design=design,
                      test_signal=signal, expected_association=expected, metadata=meta)


def _test(h: Hypothesis, report: StatsAnalysisReport = _LOOP):
    return HypothesisTester().test([h], report, _batch())[0]


# ── routing ─────────────────────────────────────────────────────────────────────────────


def test_the_named_signal_decides_not_the_largest_effect_among_the_ones_the_design_cites():
    design = ("pass_lens.pl_margin_p3 LOWER on failing cases, read on the single-letter replies "
              "(answer_extraction_audit.output_chars equal to 1).")
    pooled = _test(_hyp(design, None))                       # before the field: both, largest effect wins
    assert pooled.evidence["signal"] == "answer_extraction_audit.output_chars"
    assert pooled.status == HypothesisStatus.SUPPORTED
    named = _test(_hyp(design, "pass_lens.pl_margin_p3", "lower_on_failures"))
    assert named.evidence["routed_by"] == "test_signal"
    assert named.evidence["signal"] == "pass_lens.pl_margin_p3"
    assert named.status == HypothesisStatus.INCONCLUSIVE and named.effect_size == -0.10


def test_a_hypothesis_with_no_measured_signal_is_not_judged_on_a_word_of_its_design():
    design = ("None of the per-case signals with a result this cycle tests this claim. Next cycle, "
              "ask the model afresh to judge each of its own answers and then to revise it.")
    by_word = _test(_hyp(design, None))                      # "Next cycle" ~ ek_next_text
    assert by_word.evidence["signal"] == "expert_knockout.ek_next_text"
    assert by_word.status == HypothesisStatus.REFUTED
    stated = _test(_hyp(design, ""))
    assert stated.status == HypothesisStatus.INCONCLUSIVE
    assert stated.evidence["routed_by"] == "no_test_signal" and stated.evidence_grade == "none"
    assert "not testable this cycle" in stated.verdict and stated.effect_size is None


def test_a_named_signal_without_a_result_is_unmet_whatever_else_the_design_cites():
    tr = _test(_hyp("pass_patching.pp_restore HIGHER on failing cases; expert_knockout.ek_next_text as a control.",
                    "pass_patching.pp_restore"))
    assert tr.status == HypothesisStatus.INCONCLUSIVE and tr.evidence_grade == "none"
    assert tr.evidence["routed_by"] == "test_signal_unmet"
    assert tr.evidence["designated"] == ["pass_patching.pp_restore"] and "pp_restore" in tr.verdict


def test_a_bare_signal_name_and_a_strategy_name_are_accepted():
    bare = _test(_hyp("the margin", "pl_margin_p3"))
    assert bare.evidence["signal"] == "pass_lens.pl_margin_p3"
    contrast = _test(_hyp("answers without the image", "without_image", "lower_on_failures"))
    assert contrast.evidence["routed_by"] == "test_signal" and contrast.test_name == "mcnemar_evalue"
    assert contrast.effect_size == -0.2


def test_the_direction_printed_is_the_registered_one():
    """The text reading took the next sentence's HIGHER for this signal's direction."""
    design = ("expert_knockout.ek_next_text should be LOWER on failing cases. As supporting checks, "
              "pass_lens.pl_formed_pass should be HIGHER on failing cases.")
    tr = _test(_hyp(design, "expert_knockout.ek_next_text", "lower_on_failures"))
    assert tr.status == HypothesisStatus.SUPPORTED
    assert "predicts the signal LOWER on failures" in tr.verdict and "HIGHER" not in tr.verdict
    assert tr.evidence["expected_direction"] == "lower_in_fail"


# ── M3 side ─────────────────────────────────────────────────────────────────────────────


def test_normalising_the_field_keeps_left_out_none_and_a_name_apart():
    assert normalise_test_signal(None) is None
    assert normalise_test_signal("none") == "" and normalise_test_signal(" None ") == "" and normalise_test_signal("") == ""
    assert normalise_test_signal("`Pass_Lens.pl_margin_p3`") == "pass_lens.pl_margin_p3"
    assert normalise_test_signal("strategy contrast vs 'without_image'") == "without_image"


def _draft(signal: "str | None", test: str = "pass_lens.pl_margin_p3 LOWER on failing cases") -> HypothesisDraft:
    return HypothesisDraft(hypothesis="The looped block has not settled by its last pass.",
                           failure_mode="unsettled_iteration", test=test, test_signal=signal)


def test_the_draft_field_reaches_the_hypothesis_and_survives_a_round_trip():
    assert _to_hypothesis(_draft("pass_lens.pl_margin_p3"), "m").test_signal == "pass_lens.pl_margin_p3"
    assert _to_hypothesis(_draft("none"), "m").test_signal == ""
    assert _to_hypothesis(_draft(None), "m").test_signal is None
    for value in (None, "", "pass_lens.pl_margin_p3"):
        h = _hyp("d", value)
        assert hypothesis_from_dict(json.loads(json.dumps(hypothesis_to_dict(h)))).test_signal == value
    assert hypothesis_from_dict({"statement": "s"}).test_signal is None        # a record from before the field


def test_a_named_signal_without_a_result_is_sent_back_once_and_a_left_out_field_is_not():
    results = _LOOP.stats_results
    assert "pass_lens.pl_margin_p3" in measured_identifiers(results) and "without_image" in measured_identifiers(results)
    assert _test_signal_problems(Proposal(hypotheses=[_draft("pass_lens.pl_margin_p3")]), results) is None
    assert _test_signal_problems(Proposal(hypotheses=[_draft("none")]), results) is None
    assert _test_signal_problems(Proposal(hypotheses=[_draft(None)]), results) is None
    message = _test_signal_problems(Proposal(hypotheses=[_draft("pass_lens.settled_pass")]), results)
    assert "hypothesis 1" in message and "pass_lens.settled_pass" in message and "pass_lens.pl_margin_p3" in message


def test_the_prompt_asks_for_the_field():
    from evalrx.eval_agent.prompts.diagnosis import _DIAGNOSE_PROMPT

    assert "- test_signal:" in _DIAGNOSE_PROMPT and '"none"' in _DIAGNOSE_PROMPT
    assert "test_signal" in json.dumps(Proposal.model_json_schema())
    assert DiagnosisAgent is not None


# ── the critic's ruling ─────────────────────────────────────────────────────────────────


def test_a_supported_hypothesis_the_critic_rejected_is_contested_not_verified():
    tester = HypothesisTester()
    design, signal = "expert_knockout.ek_next_text LOWER on failing cases", "expert_knockout.ek_next_text"
    kept = tester.test([_hyp(design, signal, "lower_on_failures", critic="keep")], _LOOP, _batch())[0]
    rejected = tester.test([_hyp(design, signal, "lower_on_failures", critic="reject")], _LOOP, _batch())[0]
    assert kept.status == rejected.status == HypothesisStatus.SUPPORTED
    assert not kept.contested and rejected.contested
    assert rejected.effect_size == kept.effect_size                      # the statistics are untouched
    assert "contested" in rejected.verdict and "smaller margin" in rejected.verdict
    assert rejected.evidence["contested"] is True and "contested" not in kept.evidence
    assert tester.best_hypotheses([rejected]) == [] and tester.best_hypotheses([kept, rejected]) == [kept]
    assert not tester.stopping_criteria_met([rejected]) and tester.stopping_criteria_met([kept, rejected])


def test_a_result_that_is_not_supported_is_never_contested():
    tr = _test(_hyp("pass_lens.pl_margin_p3 LOWER", "pass_lens.pl_margin_p3", "lower_on_failures", critic="reject"))
    assert tr.status == HypothesisStatus.INCONCLUSIVE and not tr.contested and "contested" not in tr.verdict


def test_the_judge_sees_why_and_cannot_stop_as_resolved_on_a_contested_hypothesis():
    design, signal = "expert_knockout.ek_next_text LOWER on failing cases", "expert_knockout.ek_next_text"
    rejected = _test(_hyp(design, signal, "lower_on_failures", critic="reject"))
    kept = _test(_hyp(design, signal, "lower_on_failures", critic="keep"))
    entry = _board_entry(rejected)
    assert entry["status"] == "supported" and entry["contested"] is True and "smaller margin" in entry["critic_reason"]
    assert "contested" not in _board_entry(kept)
    assert not EvidenceBoard(hypotheses=[entry]).has_supported_hypothesis()
    assert EvidenceBoard(hypotheses=[entry, _board_entry(kept)]).has_supported_hypothesis()
