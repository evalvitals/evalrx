"""The looped-model layer of route S: ``loop_contrast`` at the other pass counts.

The layer is not part of ``LAYERS``. A layer no tool can answer still counts as a
coverage unit, so adding it for every model would change the value of every
candidate on the models that cannot run it; the host adds it
(``with_loop_layers``) for a model with a pass count to set.
"""

from __future__ import annotations

import pytest

from evalrx.core.capability import Capability
from evalrx.core.case import CaseBatch, FailureCase, Inputs, Label
from evalrx.eval_agent.triage import LAYERS, run_triage
from evalrx.eval_agent.triage.actions import OK, Observation, PlanStep
from evalrx.eval_agent.triage.evidence import StepEvidence
from evalrx.eval_agent.triage.explanations import CARDS
from evalrx.eval_agent.triage.routes import follow_up_values
from evalrx.eval_agent.triage.rules import LOOP_LAYERS, candidate_steps, with_loop_layers
from tests.conftest import LoopedFakeModel


def _answer(prompt: str, passes: int) -> str:
    """Stable errors of two kinds, at a run that uses 3 passes: "deep" questions come out right
    from 4 passes on, "stuck" ones are wrong at every count. The controls never move."""
    if "deep" in prompt:
        return "Yes" if passes >= 4 else "No"
    return "Yes" if "plain" in prompt else "No"


def _cases() -> CaseBatch:
    done = {"finish_reason": "stop"}
    cases = []
    for i in range(6):
        for kind in ("deep", "stuck"):
            cases.append(FailureCase(id=f"{kind}{i}", inputs=Inputs(prompt=f"Q{i} {kind}?"), expected="Yes",
                                     observed="No", label=Label.FAIL, metadata=dict(done)))
        for kind in ("plain", "plain-too"):
            cases.append(FailureCase(id=f"{kind}{i}", inputs=Inputs(prompt=f"Q{i} {kind}?"), expected="Yes",
                                     observed="Yes", label=Label.PASS, metadata=dict(done)))
    return CaseBatch(cases)


def _triage(tmp_path, model, layers, scheduler="rules"):
    ident = {"spec": "fake-loop", "arch": {"loop_passes": 3}, "generation": {"max_new_tokens": 16}}
    return run_triage(model, _cases(), out_dir=tmp_path, model_identity=ident, n_fail=12, task_kind="yes_no",
                      host_assumed_finish=True, scheduler=scheduler, layers=layers, progress=None,
                      analyzer_kwargs={"self_consistency": {"gen_kwargs": {"temperature": 1.0}}})


def _follow_ups(report):
    return {f["key"]: f for f in report["follow_ups"]}


def test_the_loop_layer_sits_after_the_last_black_box_layer_of_s_and_outside_the_default_rules():
    assert [x.rule_id for x in LAYERS if x.route == "S"] == ["Sb", "S1", "S2", "S3"]
    assert [x.rule_id for x in with_loop_layers() if x.route == "S"] == ["Sb", "Sp", "S1", "S2", "S3"]
    assert [x for x in with_loop_layers() if x.rule_id != "Sp"] == list(LAYERS)
    assert "loop_contrast" not in {s.analyzer for s in candidate_steps(LAYERS)}
    (step,) = candidate_steps(LOOP_LAYERS)
    assert step.analyzer == "loop_contrast" and step.needs_answer and not step.first_token and step.reuse


def test_the_layers_readings_are_carded_and_none_restates_the_label():
    fields = [m.field for m in CARDS["loop_contrast"]]
    assert fields == ["pass_flip_rate", "pass_flip_fewer", "pass_flip_more"]
    assert not any(f.startswith(("fixed_", "broken_")) for f in fields)


@pytest.mark.parametrize("scheduler", ["rules", "scored"])
def test_a_looped_model_is_asked_at_its_other_pass_counts_on_route_s(tmp_path, scheduler):
    model = LoopedFakeModel(_answer, passes=3, modalities={"text"})
    report = _triage(tmp_path, model, with_loop_layers(), scheduler)
    assert {tuple(r["routes"]) for r in report["cases"] if r["label"] == "fail"} == {("S",)}
    row = _follow_ups(report)["loop_contrast"]
    assert (row["route"], row["rule_id"], row["statuses"]) == ("S", "Sp", [OK])
    fail, control = row["reading"]["route_fail"]["means"], row["reading"]["controls"]["means"]
    # half the stable errors ("deep") move above the run's 3 passes; none moves below; no control moves
    assert (fail["pass_flip_more"], fail["pass_flip_fewer"], fail["pass_flip_rate"]) == (0.5, 0.0, 0.25)
    assert (fail["changed_p4"], fail["changed_p5"], fail["changed_p1"], fail["changed_p2"]) == (0.5, 0.5, 0.0, 0.0)
    assert set(control.values()) == {0.0}
    outcome = report["outcomes"]["S"]["loop_contrast"]
    assert outcome["pass_flip_more"]["observed"] == "up" and outcome["pass_flip_fewer"]["observed"] == "same"
    state = next(x for r in report["routes"] if r["route"] == "S" for x in r["layers"] if x["rule_id"] == "Sp")
    assert state["state"] == "done" and state["via"] == "loop_contrast"
    assert model.loop_passes() == 3
    assert report["checks"]["only_rule_actions"] and report["checks"]["no_zero_for_failure"]


def test_the_default_rules_never_change_the_pass_count(tmp_path):
    model = LoopedFakeModel(_answer, passes=3, modalities={"text"})
    report = _triage(tmp_path, model, LAYERS)
    assert "loop_contrast" not in {e["key"] for e in report["executions"]}
    assert {passes for _, passes in model.asked} == {3}


def test_on_a_model_without_the_knob_the_layer_is_exhausted_before_anything_is_spent(tmp_path):
    model = LoopedFakeModel(_answer, passes=3, modalities={"text"}, capabilities={Capability.GENERATE})
    report = _triage(tmp_path, model, with_loop_layers())
    assert "loop_contrast" not in {e["key"] for e in report["executions"]}
    state = next(x for r in report["routes"] if r["route"] == "S" for x in r["layers"] if x["rule_id"] == "Sp")
    assert state["state"] == "exhausted"
    assert state["tried"] == [{"key": "loop_contrast", "status": "unsupported",
                               "reason": "model lacks capabilities ['loop_passes']"}]


def _observation(base: int, answers: dict[str, str]) -> StepEvidence:
    names = {"baseline": base, **{f"p{n}": n for n in (1, 2, 3, 4) if n != base}}
    outputs = {name: {"c": answers[name]} for name in names}
    ev = StepEvidence(PlanStep("loop_contrast", {}, "Sp", "re-ask", keep_artifacts=("outputs",)))
    ev.add(Observation(action_id="a", analyzer="loop_contrast", attempt=1, status=OK, params={}, planned_ids=["c"],
                       measured_ids=["c"], findings={"base_passes": base, "passes": names, "by_strategy": {},
                                                     "per_case": [{"sample_id": "c", "pass_sensitivity": 0.5}],
                                                     "artifacts": {"outputs": outputs}}))
    return ev


def _case():
    return FailureCase(id="c", inputs=Inputs(prompt="q"), expected="Yes", observed="No", label=Label.FAIL)


def test_the_shares_are_taken_over_the_counts_on_each_side_of_the_runs_own():
    ev = _observation(2, {"baseline": "No", "p1": "No", "p3": "Yes", "p4": "No"})
    values = follow_up_values(ev, _case())["values"]
    assert (values["changed_p1"], values["changed_p3"], values["changed_p4"]) == (0.0, 1.0, 0.0)
    assert values["pass_flip_fewer"] == 0.0 and values["pass_flip_more"] == 0.5
    assert values["pass_flip_rate"] == pytest.approx(1 / 3)
    assert values["pass_sensitivity"] == 0.5   # the analyzer's own coarse reading is kept beside them


def test_a_run_at_the_lowest_count_has_no_share_below_it():
    ev = _observation(1, {"baseline": "No", "p2": "Yes", "p3": "Yes", "p4": "No"})
    values = follow_up_values(ev, _case())["values"]
    assert "pass_flip_fewer" not in values
    assert values["pass_flip_more"] == values["pass_flip_rate"] == pytest.approx(2 / 3)


def test_a_count_whose_answer_is_unreadable_is_left_out_of_its_share():
    ev = _observation(2, {"baseline": "No", "p1": "No", "p3": "", "p4": "Yes"})
    values = follow_up_values(ev, _case())["values"]
    assert "changed_p3" not in values and values["pass_flip_more"] == 1.0
    assert values["pass_flip_rate"] == 0.5
