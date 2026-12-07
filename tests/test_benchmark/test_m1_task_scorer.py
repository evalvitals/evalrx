"""M1 analyzers that grade an answer grade it with the task's scorer.

Built with constructor defaults they read ``case.expected`` more loosely than the
scorer that set the PASS / FAIL labels, so what a probe called correct was not what
the label called correct. The runner hands every such analyzer the task's scorer.
"""
from __future__ import annotations

import inspect

import pytest

from evalrx.analyzers.perturbation.prompt_contrast import _default_score
from evalrx.benchmark import runner
from evalrx.benchmark import tasks as T
from evalrx.benchmark.models import resolve
from evalrx.benchmark.run import build_parser
from evalrx.core.case import FailureCase, Inputs
from evalrx.core.registry import registry
from evalrx.probing.toolbox import build_probe

#: a ``score_fn`` that is not an answer scorer: it values a masked input or a raw output
_OTHER_SCORE_FN = {"mm_shap", "rise"}


def _args(*extra):
    return build_parser().parse_args(["--modality", "vlm", "--model", "qwen3.5-2b", "--dataset", "charxiv_rq", *extra])


def _overrides(task=None, backend="hf_local"):
    return runner._m1_analyzer_overrides(resolve("qwen3.5-2b", "vlm", backend), _args(), task or T.get("charxiv_rq"))


def _loose_case():
    """Gold ``E2``, output ``E1, E2``: the gold is in the output, the output is not the gold."""
    return FailureCase(id="c", inputs=Inputs(prompt="q"), expected=["E2"], observed="E1, E2",
                       metadata={"task": "exact_or_numeric", "gold": "E2", "dataset": "charxiv_rq"})


def test_the_default_reading_and_the_task_scorer_disagree_on_a_gold_inside_a_longer_answer():
    case = _loose_case()
    assert _default_score(case, case.observed) is True
    assert T.score_case(case, case.observed) is False


def test_every_answer_grading_analyzer_is_built_with_the_task_scorer():
    overrides, case = _overrides(), _loose_case()
    for name in runner._SCORE_FN_M1:
        assert overrides[name].score_fn is T.score_case
        assert overrides[name].score_fn(case, case.observed) is False
    for name in runner._GRADER_M1:
        assert overrides[name].grader(case.observed, case) is False
        assert overrides[name].grader("E2", case) is True


def test_the_scorer_is_given_on_a_backend_that_takes_no_sampling_settings_per_call():
    served = _overrides(backend="endpoint")
    assert set(runner._SCORE_FN_M1) | set(runner._GRADER_M1) <= set(served)
    assert served["coverage_verification_gap"].gen_kwargs == {}


def test_the_resampling_analyzers_keep_their_sampling_settings_beside_the_scorer():
    overrides = _overrides()
    assert overrides["self_consistency"].gen_kwargs["temperature"] == 1.0
    coverage = overrides["coverage_verification_gap"]
    assert coverage.gen_kwargs["temperature"] == 1.0 and coverage.grader is runner._task_grader


def test_a_call_with_its_own_arguments_keeps_the_scorer():
    overrides = _overrides()
    contrast = build_probe("prompt_contrast", {"max_cases": 40}, overrides=overrides)
    assert contrast.max_cases == 40 and contrast.score_fn is T.score_case
    repair = build_probe("self_repair", {"max_cases": 40}, overrides=overrides)
    assert repair.max_cases == 40 and repair.grader is runner._task_grader


def test_a_reason_first_task_compares_the_answers_the_outputs_commit_to():
    assert _overrides()["modality_ablation"].answer_fn is None
    assert _overrides(T.reason_first(T.get("charxiv_rq")))["modality_ablation"].answer_fn is T.answer_key


@pytest.mark.parametrize("flags", [(), ("--diagnosis-mode", "fixed", "--m1-selection", "pinned")])
def test_the_probe_agent_of_either_route_gets_them(flags):
    args = _args(*flags)
    agent = runner._probe_agent(args, T.get("charxiv_rq"), resolve("qwen3.5-2b", "vlm", "hf_local"),
                                model=None, judge=None, coder_cfg=None, config={})
    assert agent._overrides["loop_contrast"].score_fn is T.score_case
    assert agent._overrides["self_repair"].grader is runner._task_grader


def test_no_registered_answer_grader_is_left_on_its_default():
    """A new analyzer with a ``score_fn`` / ``grader`` it can be built without belongs in the tables."""
    listed = set(runner._SCORE_FN_M1) | set(runner._GRADER_M1)
    for name in registry.analyzers.list():
        params = inspect.signature(registry.analyzers.get(name).__init__).parameters
        required = [n for n, p in params.items() if n != "self" and p.default is inspect.Parameter.empty
                    and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
        if required or name in _OTHER_SCORE_FN:
            continue  # the host builds it (it supplies the grader with the rest), or it scores something else
        if "score_fn" in params or "grader" in params:
            assert name in listed, f"{name} grades an answer and is not given the task's scorer"
