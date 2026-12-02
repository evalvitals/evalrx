"""LoopContrastAnalyzer: the same question at the other pass counts of a looped model.

The output is ``prompt_contrast``'s shape with pass counts for strategies
(``by_strategy`` with a re-asked ``baseline``), so the paired statistics read it
unchanged; ``passes`` maps the names back to the counts.
"""

from __future__ import annotations

import pytest

from evalrx.analyzers.perturbation.loop_contrast import LoopContrastAnalyzer
from evalrx.core.capability import Capability, CapabilityError
from evalrx.core.case import CaseBatch, FailureCase, Inputs, Label
from tests.conftest import FakeModel, LoopedFakeModel

YES = {"all_of": ["yes"], "none_of": ["no"]}
NO = {"all_of": ["no"], "none_of": ["yes"]}


def _answer(prompt: str, passes: int) -> str:
    """Three kinds of case, at a run that uses 3 passes:

    - "needs more": wrong up to 3 passes, right from 4 (not settled yet);
    - "overshoots": right at 1 and 2, wrong from 3 (iterated past it);
    - "steady":     the same answer at every count.
    """
    if "needs more" in prompt:
        return "Yes." if passes >= 4 else "No."
    if "overshoots" in prompt:
        return "Yes." if passes <= 2 else "No."
    return "No."


def _batch() -> CaseBatch:
    return CaseBatch([
        FailureCase(id="more", inputs=Inputs(prompt="needs more: is it there?"), expected=YES, label=Label.FAIL),
        FailureCase(id="over", inputs=Inputs(prompt="overshoots: is it there?"), expected=YES, label=Label.FAIL),
        FailureCase(id="steady_fail", inputs=Inputs(prompt="steady: is it there?"), expected=YES, label=Label.FAIL),
        FailureCase(id="steady_pass", inputs=Inputs(prompt="steady: is it gone?"), expected=NO, label=Label.PASS),
    ])


def test_every_other_count_is_asked_once_per_case_with_the_runs_own_as_the_baseline():
    model = LoopedFakeModel(_answer, passes=3)
    res = LoopContrastAnalyzer().run(model, _batch())
    f = res.findings
    assert f["base_passes"] == 3
    assert f["passes"] == {"baseline": 3, "p1": 1, "p2": 2, "p4": 4, "p5": 5}
    assert f["n_cases"] == 4 and f["n_strategies"] == 5 and f["n_unscored"] == 0
    # one generation per case and count, at that count, with the prompt untouched
    assert sorted(model.asked) == sorted((c.inputs.prompt, p) for c in _batch() for p in (1, 2, 3, 4, 5))
    assert model.loop_passes() == 3   # restored


def test_by_strategy_scores_each_count_against_the_rubric():
    bs = LoopContrastAnalyzer().run(LoopedFakeModel(_answer, passes=3), _batch()).findings["by_strategy"]
    assert bs["baseline"] == {"more": 0.0, "over": 0.0, "steady_fail": 0.0, "steady_pass": 1.0}
    assert bs["p1"] == bs["p2"] == {"more": 0.0, "over": 1.0, "steady_fail": 0.0, "steady_pass": 1.0}
    assert bs["p4"] == bs["p5"] == {"more": 1.0, "over": 0.0, "steady_fail": 0.0, "steady_pass": 1.0}


def test_summary_rates_and_repair_counts():
    f = LoopContrastAnalyzer().run(LoopedFakeModel(_answer, passes=3), _batch()).findings
    assert f["success_rate_baseline"] == 0.25 and f["success_rate_p1"] == 0.5 and f["success_rate_p5"] == 0.5
    assert f["n_fixed_by_p1"] == 1 and f["n_fixed_by_p4"] == 1
    assert all(f[f"n_broken_by_p{n}"] == 0 for n in (1, 2, 4, 5))


def test_pass_sensitivity_is_about_the_answer_moving_not_about_being_right():
    rows = {r["sample_id"]: r["pass_sensitivity"]
            for r in LoopContrastAnalyzer().run(LoopedFakeModel(_answer, passes=3), _batch()).findings["per_case"]}
    # 5 answers: "more" and "over" give the minority answer at 2 counts; the steady cases never move
    assert rows == {"more": 0.4, "over": 0.4, "steady_fail": 0.0, "steady_pass": 0.0}


def test_repair_flags_stay_in_the_artifacts_and_the_outputs_are_kept_whole():
    res = LoopContrastAnalyzer().run(LoopedFakeModel(_answer, passes=3), _batch())
    assert all(not k.startswith(("fixed_by_", "broken_by_")) for row in res.findings["per_case"] for k in row)
    flips = {e["sample_id"]: e for e in res.artifacts["per_case"]}
    assert flips["more"]["fixed_by_p4"] and not flips["more"]["fixed_by_p2"]
    assert flips["over"]["fixed_by_p1"] and not flips["over"]["fixed_by_p5"]
    assert set(res.artifacts["outputs"]) == {"baseline", "p1", "p2", "p4", "p5"}
    assert res.artifacts["outputs"]["p4"]["more"] == "Yes."


def test_a_subset_of_counts_and_a_run_at_the_lowest_count():
    model = LoopedFakeModel(_answer, passes=1)
    f = LoopContrastAnalyzer(passes=(1, 2, 4)).run(model, _batch()).findings
    assert f["passes"] == {"baseline": 1, "p2": 2, "p4": 4}   # the run's own count is the baseline, once
    assert f["by_strategy"]["baseline"]["over"] == 1.0 and f["by_strategy"]["p4"]["over"] == 0.0
    assert f["n_broken_by_p4"] == 1


def test_a_count_the_model_does_not_offer_is_refused():
    with pytest.raises(ValueError, match=r"pass counts \[9\] are not among the model's"):
        LoopContrastAnalyzer(passes=(2, 9)).run(LoopedFakeModel(_answer), _batch())


def test_a_model_without_a_pass_count_to_set_is_gated_off():
    with pytest.raises(CapabilityError):
        LoopContrastAnalyzer().run(FakeModel(capabilities={Capability.GENERATE}), _batch())


def test_generation_settings_reach_every_re_ask():
    seen = []

    class Recording(LoopedFakeModel):
        def generate(self, inputs, **kwargs):
            seen.append(kwargs)
            return super().generate(inputs, **kwargs)

    LoopContrastAnalyzer(passes=(2,), gen_kwargs={"max_new_tokens": 8}).run(Recording(_answer), _batch())
    assert seen == [{"max_new_tokens": 8}] * 8


def test_the_count_is_restored_when_a_generation_raises():
    def boom(prompt, passes):
        if passes == 4:
            raise RuntimeError("out of memory")
        return "No."

    model = LoopedFakeModel(boom, passes=3)
    with pytest.raises(RuntimeError):
        LoopContrastAnalyzer().run(model, _batch())
    assert model.loop_passes() == 3
