"""Parametrized contract tests for every Analyzer — pyod-style baseline suite.

Every registered analyzer must pass suites 1 and 3 automatically.
Suites 2 and 4 require a manual entry when adding a new analyzer:
add it to _RUNNABLE (if it can run in CI) or _STUBS (if _run raises
NotImplementedError), and document any exclusion in _SKIPPED_REASON.
The coverage test (test_contract_coverage_is_complete) enforces this.

    Suite 1 · CLASS METADATA     all registered analyzers, no model needed.
    Suite 2 · RESULT CONTRACT    runnable analyzers only (see _RUNNABLE).
    Suite 3 · CAPABILITY GATING  every analyzer with non-empty requires.
    Suite 4 · STUB TRACKING      Stage-2 stubs that must raise NotImplementedError.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

import evalrx  # noqa: F401 — side-effect: registers all analyzers
from evalrx.analyzers.agent.counterfactual import CounterfactualReplay
from evalrx.analyzers.agent.first_error_judge import FirstErrorJudge
from evalrx.analyzers.agent.ignored_obs import IgnoredObservationDetector
from evalrx.analyzers.agent.loop_detect import LoopDetector
from evalrx.analyzers.agent.reliability import ReliabilityProbe
from evalrx.analyzers.agent.tool_shap import ToolShap
from evalrx.analyzers.agent.trajectory_rubric import TrajectoryRubricJudge
from evalrx.analyzers.attention.rollout import AttentionRolloutAnalyzer
from evalrx.analyzers.attention.sink import AttentionSinkAnalyzer
from evalrx.analyzers.attention.summary import AttentionAnalyzer
from evalrx.analyzers.geometry.cka import CKAAnalyzer
from evalrx.analyzers.geometry.linear_probe import LinearProbeAnalyzer
from evalrx.analyzers.hallucination.chair import CHAIRAnalyzer
from evalrx.analyzers.hallucination.opera import OPERAAnalyzer
from evalrx.analyzers.hallucination.pope import POPEAnalyzer
from evalrx.analyzers.hallucination.selfcheck import SelfCheckConsistencyAnalyzer
from evalrx.analyzers.hallucination.vcd import VCDAnalyzer
from evalrx.analyzers.lens.layer_contrast import LayerContrastAnalyzer
from evalrx.analyzers.lens.logit_lens import LogitLensAnalyzer
from evalrx.analyzers.lens.tuned_lens import TunedLensAnalyzer
from evalrx.analyzers.perturbation.context_shap import ContextShapAnalyzer
from evalrx.analyzers.perturbation.cot_faithfulness import CoTFaithfulnessAnalyzer
from evalrx.analyzers.perturbation.format_sensitivity import FormatSensitivityAnalyzer
from evalrx.analyzers.perturbation.loop_contrast import LoopContrastAnalyzer
from evalrx.analyzers.perturbation.mm_shap import MMShapAnalyzer
from evalrx.analyzers.perturbation.modality_ablation import ModalityAblationAnalyzer
from evalrx.analyzers.perturbation.perturbation_battery import PerturbationBattery
from evalrx.analyzers.perturbation.prompt_contrast import PromptContrastAnalyzer
from evalrx.analyzers.reasoning.answer_extraction_audit import AnswerExtractionAudit
from evalrx.analyzers.reasoning.arith_audit import ArithmeticAudit
from evalrx.analyzers.reasoning.contamination import ContaminationProbe
from evalrx.analyzers.reasoning.knowledge_split import KnowledgeReasoningSplit
from evalrx.analyzers.reasoning.self_repair import SelfRepairAnalyzer
from evalrx.analyzers.reasoning.step_rollout_value import StepRolloutValueAnalyzer
from evalrx.analyzers.reasoning.termination_audit import TerminationAudit
from evalrx.analyzers.uncertainty.calibration import CalibrationAnalyzer
from evalrx.analyzers.uncertainty.coverage_gap import CoverageVerificationGap
from evalrx.analyzers.uncertainty.entropy import TokenEntropyAnalyzer
from evalrx.analyzers.uncertainty.logprob_entropy import LogprobEntropyAnalyzer
from evalrx.analyzers.uncertainty.self_consistency import SelfConsistencyAnalyzer
from evalrx.analyzers.uncertainty.verbalized_conf import VerbalizedConfidenceAnalyzer
from evalrx.analyzers.weights import (
    WeightEditAudit,
    WeightEditContinuationAudit,
    WeightEditStructure,
)
from evalrx.core.capability import Capability, CapabilityError
from evalrx.core.case import CaseBatch, FailureCase, Inputs, Label, Step, StepRole, Trajectory
from evalrx.core.registry import registry
from evalrx.core.result import Result
from evalrx.datasets import cases_from_records
from evalrx.wsp import TensorEdit, WeightEdit
from tests.conftest import FakeModel, LoopedFakeModel

# ── shared fixtures ────────────────────────────────────────────────────────────

# One model with every text-domain capability so any text-path analyzer can run.
_FULL = FakeModel(
    capabilities={
        Capability.GENERATE,
        Capability.ATTENTION,
        Capability.HIDDEN_STATES,
        Capability.LOGITS,
        Capability.LOGPROBS,
        Capability.TOOL_CALLS,
    }
)

_STANDARD = "the quick brown fox"

# Labelled batch for analyzers that need PASS/FAIL supervision (linear_probe).
_LABELLED = CaseBatch([
    FailureCase(inputs=Inputs(prompt=f"probe case {i}"),
                label=Label.FAIL if i % 2 else Label.PASS)
    for i in range(16)
])


class ScriptedFakeModel(FakeModel):
    """FakeModel variant with deterministic generate() outputs for behavior checks."""

    def __init__(self, answers: list[str], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._answers = answers
        self._i = 0

    def generate(self, inputs, **kwargs) -> str:
        answer = self._answers[self._i % len(self._answers)]
        self._i += 1
        return answer


_JUDGE_MODEL = ScriptedFakeModel(
    answers=["STEP: 2"],
    capabilities={
        Capability.GENERATE,
        Capability.ATTENTION,
        Capability.HIDDEN_STATES,
        Capability.LOGITS,
        Capability.LOGPROBS,
        Capability.TOOL_CALLS,
    },
)


def _traj_batch() -> CaseBatch:
    """Actor → tool error → actor repeats: exercises loop-detect and ignored-obs."""
    traj = Trajectory(
        sample_id="s0",
        goal="open file",
        outcome=Label.FAIL,
        steps=[
            Step(idx=0, role=StepRole.USER,  content="open file"),
            Step(idx=1, role=StepRole.ACTOR, tool_call={"name": "open", "args": {"path": "/tmp"}}),
            Step(idx=2, role=StepRole.TOOL,  observation="Error: permission denied"),
            Step(idx=3, role=StepRole.ACTOR, tool_call={"name": "open", "args": {"path": "/tmp"}}),
        ],
    )
    case = FailureCase(inputs=Inputs(prompt="open file"), trajectory=traj, label=Label.FAIL)
    return CaseBatch([case])


def _pope_batch() -> CaseBatch:
    return cases_from_records([
        {"question": "Is there a dog?", "pope_label": "yes"},
        {"question": "Is there a cat?", "pope_label": "no"},
    ])


def _chair_batch() -> CaseBatch:
    return cases_from_records(
        [{"caption_goal": "describe the image", "gt_objects": ["dog"]}],
        prompt_key="caption_goal",
    )


def _contrast_batch() -> CaseBatch:
    case = FailureCase(
        inputs=Inputs(prompt="Is there a dog?"),
        expected={"all_of": ["yes"], "none_of": ["no"]},
        label=Label.FAIL,
    )
    return CaseBatch([case])


def _ablation_batch() -> CaseBatch:
    """Two audio cases — enough for the swap mode to find a donor."""
    return CaseBatch([
        FailureCase(
            id=f"abl{i}",
            inputs=Inputs(prompt="What do you hear?", audio=f"clip{i}.wav"),
            expected={"all_of": ["dog"]},
            label=Label.FAIL,
        )
        for i in range(2)
    ])


class _SlotSensitiveModel(FakeModel):
    """Answers from the audio slot, so ablating it visibly moves the answer."""

    def generate(self, inputs, **kwargs) -> str:
        audio = getattr(inputs, "audio", None)
        return f"a dog in {audio}" if audio else "I cannot hear anything"


def _reasoning_batch() -> CaseBatch:
    """One FAIL carrying an arithmetic slip, one clean PASS — graded, so the
    reasoning probes reach every gold-dependent column."""
    return CaseBatch([
        FailureCase(
            inputs=Inputs(prompt="Alice has 5 apples and Bob gives her 3 more. How many?"),
            observed="She has 5 + 3 = 9 apples.\nAnswer: 9",
            expected="8",
            label=Label.FAIL,
        ),
        FailureCase(
            inputs=Inputs(prompt="Carol has 2 pears and Dan gives her 2 more. How many?"),
            observed="She has 2 + 2 = 4 pears.\nAnswer: 4",
            expected="4",
            label=Label.PASS,
        ),
    ])


def _long_prompt_batch() -> CaseBatch:
    """A prompt long enough to split into two halves for the contamination probe."""
    return CaseBatch([
        FailureCase(
            inputs=Inputs(prompt=" ".join(f"token{i}" for i in range(40))),
            expected="x",
            label=Label.PASS,
        )
    ])


# ── analyzers excluded from suite 2, with documented reasons ──────────────────
# When adding a new analyzer: either add it to _RUNNABLE/_STUBS below, or add an
# entry here explaining why it is excluded. The coverage test will catch omissions.
_SKIPPED_REASON: dict[str, str] = {
    # Requires a live PIL image; no FakeModel path.
    "relative_attention": "VLM-only: needs case.inputs.image (PIL image)",
    "vl_shap":            "VLM-only: needs case.inputs.image (PIL image)",
    # Requires a backward pass through a live torch module (FakeModel has neither).
    "gradcam":           "needs a live torch module + GRADIENTS; see test_intervention_analyzers.py",
    "generic_attention": "needs a live torch module + GRADIENTS; see test_intervention_analyzers.py",
    # score_fn is mandatory at run time with no useful default.
    "rise": "requires a user-supplied score_fn(output)->float; no sensible default",
    # Write-side white-box analyzers act on a live torch module (hooks / an
    # attention function), which FakeModel does not have. Their result contract
    # runs against a tiny real Qwen-VL in test_intervention_analyzers.py.
    "attention_knockout": "needs a live torch module; see test_intervention_analyzers.py",
    "causal_trace":       "needs a live torch module; see test_intervention_analyzers.py",
    "attribution_patching": "needs a live torch module; see test_intervention_analyzers.py",
    "path_patching":      "needs a live torch module; see test_intervention_analyzers.py",
    "patchscope":         "needs a live torch module; see test_intervention_analyzers.py",
    "attention_temperature": "needs a live torch module; see test_intervention_analyzers.py",
    "embed_lens":         "needs a live torch module; see test_intervention_analyzers.py",
    "attention_sensitivity": "needs a live torch module; see test_intervention_analyzers.py",
    "head_attribution":   "needs a live torch module; see test_intervention_analyzers.py",
    # Read a real looped / mixture-of-experts stack (the pass count of the live config,
    # a hook on each layer's router); their contracts run against tiny real models.
    "pass_lens":    "needs a real looped model; see test_pass_lens.py",
    "pass_patching": "needs a real looped model; see test_pass_patching.py",
    "router_usage": "needs a live mixture-of-experts module; see test_router_usage.py",
    "expert_knockout": "needs a live mixture-of-experts module; see test_routing_writes.py",
    "routing_patching": "needs a live mixture-of-experts module; see test_routing_writes.py",
    # Weight-edit analyzers take the edit as a constructor argument and write it
    # into a live torch module. Their result contract runs against a model with
    # a planted defect in test_weight_edit_analyzers.py.
    "weight_edit_structure": "needs a WeightEdit + live torch module; see test_weight_edit_analyzers.py",
    "weight_edit_audit":     "needs a WeightEdit + live torch module; see test_weight_edit_analyzers.py",
    "weight_edit_continuation_audit":
        "needs a WeightEdit + live torch module; see test_weight_edit_continuation.py",
}


# ── scripted runners for the intervention probes (stateless: safe to re-run) ──
def _graded_batch() -> CaseBatch:
    return CaseBatch([FailureCase(inputs=Inputs(prompt="Is there a dog?"), expected="yes")])


def _mini_traj(answer: str, tools: list[str]) -> Trajectory:
    steps = [Step(idx=0, role=StepRole.USER, content="Is there a dog?")]
    for i, name in enumerate(tools):
        steps.append(Step(idx=len(steps), role=StepRole.ACTOR,
                          tool_call={"name": name, "args": {"i": i}}, span={"turn": i + 1}))
        steps.append(Step(idx=len(steps), role=StepRole.TOOL, content=name, observation="ok"))
    steps.append(Step(idx=len(steps), role=StepRole.ACTOR, content=answer))
    return Trajectory(sample_id="r0", goal="Is there a dog?", steps=steps, final_answer=answer,
                      metrics={"terminated": "final", "n_tool_calls": len(tools)})


def _scripted_runs_fn(case, k):
    # 2 passes + 1 fail with differing tool sequences: flaky, diverse, gradable.
    return [_mini_traj("Yes, a dog.", ["zoom"]),
            _mini_traj("Yes, a dog.", ["zoom"]),
            _mini_traj("No dog visible.", ["zoom", "zoom"])][:k]


def _scripted_run_with_tools(case, tool_names):
    # Passing depends ONLY on zoom being available -> exact Shapley is knowable.
    return _mini_traj("yes, a dog." if "zoom" in tool_names else "no.", list(tool_names))


_RUBRIC_JUDGE = ScriptedFakeModel(
    answers=['{"failure_mode": "FM-LOOP", "rubric": {"grounding": 1, "tool_choice": 2, '
             '"tool_args": 1, "evidence_use": 0, "answer_quality": 1}, '
             '"first_error_step": 3, "rationale": "repeats the same call"}'],
    capabilities={Capability.GENERATE},
)


# ── suite 2: (analyzer, model, data) triples for runnable analyzers ────────────
# Each call to _traj_batch() / _pope_batch() / _chair_batch() creates a fresh
# CaseBatch so tests are isolated even if an analyzer mutates its input cases.

def _mc_batch() -> CaseBatch:
    """Two-option MC case; options parseable from the prompt, observed = 'A'."""
    return CaseBatch([
        FailureCase(
            inputs=Inputs(prompt="What colour is the sky?\nA. red\nB. blue\nAnswer with the letter."),
            observed="A",
            label=Label.FAIL,
        )
    ])


def _context_batch() -> CaseBatch:
    ctx = "Alice owns a red car.\n\nBob owns a blue car."
    return CaseBatch([
        FailureCase(
            inputs=Inputs(prompt=f"Context:\n{ctx}\n\nWhat colour is Alice's car?"),
            observed="red",
            label=Label.PASS,
            metadata={"context": ctx},
        )
    ])


_RUNNABLE: list[tuple[Any, Any, Any]] = [
    # attention
    (AttentionAnalyzer(),            _FULL, _STANDARD),
    (AttentionRolloutAnalyzer(),     _FULL, _STANDARD),
    (AttentionSinkAnalyzer(),        _FULL, _STANDARD),
    # lens
    (LogitLensAnalyzer(),            _FULL, _STANDARD),
    (TunedLensAnalyzer(steps=20),    _FULL, _STANDARD),
    # uncertainty
    (TokenEntropyAnalyzer(),         _FULL, _STANDARD),
    (LogprobEntropyAnalyzer(),       _FULL, _STANDARD),
    (SelfConsistencyAnalyzer(n=2),   _FULL, _STANDARD),
    (VerbalizedConfidenceAnalyzer(), ScriptedFakeModel(
        answers=["final answer\nConfidence: 80"],
        capabilities={Capability.GENERATE},
    ), _STANDARD),
    # geometry
    (CKAAnalyzer(),                  _FULL, _STANDARD),
    (LinearProbeAnalyzer(epochs=50), _FULL, _LABELLED),
    # perturbation — text path; default scorer falls back to model.logprobs
    (MMShapAnalyzer(n_samples=4),    _FULL, _STANDARD),
    (ModalityAblationAnalyzer(),     _SlotSensitiveModel(
        capabilities={Capability.GENERATE},
        modalities={"text", "audio"},
    ), _ablation_batch()),
    # agent analyzers — all consume a Trajectory-bearing CaseBatch
    (LoopDetector(),                 None,  _traj_batch()),
    (IgnoredObservationDetector(),   None,  _traj_batch()),
    (FirstErrorJudge(),              _JUDGE_MODEL, _traj_batch()),
    (CounterfactualReplay(rerun_fn=lambda traj, idx, seed: True, n_replays=2),
                                     _FULL, _traj_batch()),
    (TrajectoryRubricJudge(judge=_RUBRIC_JUDGE), None, _traj_batch()),
    (ReliabilityProbe(runs_fn=_scripted_runs_fn, k=3), None, _graded_batch()),
    (ToolShap(run_with_tools=_scripted_run_with_tools, tool_names=["zoom", "detect"]),
                                     None, _graded_batch()),
    # hallucination — GENERATE-based; modality filtering is in registry discovery,
    # not in _check_capabilities, so a text FakeModel reaches _run correctly.
    (POPEAnalyzer(), ScriptedFakeModel(
        answers=["yes", "no"],
        capabilities={Capability.GENERATE},
        modalities={"image"},
    ), _pope_batch()),
    (CHAIRAnalyzer(object_vocab=["dog", "cat"]), ScriptedFakeModel(
        answers=["a dog"],
        capabilities={Capability.GENERATE},
        modalities={"image"},
    ), _chair_batch()),
    (PromptContrastAnalyzer(), ScriptedFakeModel(
        answers=["yes"],  # repeated for every strategy call
        capabilities={Capability.GENERATE},
    ), _contrast_batch()),
    # a looped model: the same answer at every pass count
    (LoopContrastAnalyzer(), LoopedFakeModel(lambda prompt, passes: "yes"), _contrast_batch()),
    # text probes (2026-08)
    (SelfCheckConsistencyAnalyzer(n_samples=2), ScriptedFakeModel(
        answers=["The sky is blue today. Paris is in France."],
        capabilities={Capability.GENERATE},
    ), _STANDARD),
    (FormatSensitivityAnalyzer(n_variants=2), ScriptedFakeModel(
        answers=["B"],  # rotated variant answers
        capabilities={Capability.GENERATE},
    ), _mc_batch()),
    (CoTFaithfulnessAnalyzer(truncation_fracs=(0.5,)), ScriptedFakeModel(
        answers=["4", "Step one holds. Step two follows.\nAnswer: 4", "Answer: 4"],
        capabilities={Capability.GENERATE},
    ), _mc_batch()),
    (LayerContrastAnalyzer(max_cases=2),  _FULL, _STANDARD),
    (ContextShapAnalyzer(n_samples=4), ScriptedFakeModel(
        answers=["red"],
        capabilities={Capability.GENERATE},
    ), _context_batch()),
    (CalibrationAnalyzer(n_bins=4, max_cases=16), ScriptedFakeModel(
        answers=["final answer\nConfidence: 80"],
        capabilities={Capability.GENERATE, Capability.LOGPROBS},
    ), _LABELLED),
    # reasoning probes (2026-08)
    (AnswerExtractionAudit(), None, _reasoning_batch()),
    (TerminationAudit(), ScriptedFakeModel(
        answers=["...and so\nAnswer: 8"],
        capabilities={Capability.GENERATE},
    ), _reasoning_batch()),
    (ArithmeticAudit(), None, _reasoning_batch()),
    (SelfRepairAnalyzer(), ScriptedFakeModel(
        answers=["INCORRECT", "Answer: 8"],
        capabilities={Capability.GENERATE},
    ), _reasoning_batch()),
    (StepRolloutValueAnalyzer(n_rollouts=2, gen_kwargs={"temperature": 0.8}), ScriptedFakeModel(
        answers=["Answer: 8"],
        capabilities={Capability.GENERATE},
    ), _reasoning_batch()),
    (KnowledgeReasoningSplit(), ScriptedFakeModel(
        answers=["Answer: 8", "Answer: 8", "- a fact", "Answer: 8"],
        capabilities={Capability.GENERATE},
    ), _reasoning_batch()),
    (ContaminationProbe(dataset_name="FakeBench", ngram=3), ScriptedFakeModel(
        answers=["token20 token21 token22"],
        capabilities={Capability.GENERATE},
    ), _long_prompt_batch()),
    (PerturbationBattery(), ScriptedFakeModel(
        answers=["Answer: 8"],
        capabilities={Capability.GENERATE},
    ), _reasoning_batch()),
    (CoverageVerificationGap(k=3, gen_kwargs={"temperature": 0.8}), ScriptedFakeModel(
        answers=["Answer: 8", "Answer: 9", "Answer: 9"],
        capabilities={Capability.GENERATE},
    ), _reasoning_batch()),
]
_RUNNABLE_IDS = [a.name for a, _, _ in _RUNNABLE]


# pyod-style behavioral contracts: each runnable analyzer declares the stable
# user-facing findings it must produce, plus lightweight invariants on values.
_EXPECTED_FINDING_KEYS: dict[str, set[str]] = {
    "attention": {
        "num_layers", "num_heads", "seq_len", "summary_layer", "summary_head",
        "top_attended_tokens", "mean_attention_entropy", "n_cases_analyzed", "per_case",
    },
    "attention_rollout": {"seq_len", "n_layers", "top_rollout_tokens"},
    "attention_sink": {
        "n_layers", "sink_token", "mean_sink_mass", "per_layer_sink", "n_cases_analyzed", "per_case",
    },
    "logit_lens": {"n_layers", "pos", "per_layer_top", "per_case", "final_norm_applied"},
    "tuned_lens": {
        "n_cases_analyzed", "n_layers", "n_train_tokens", "fit_kl_per_layer", "fit_kl_mean",
        "final_norm_applied", "per_case",
    },
    "linear_probe": {
        "n_layers", "n_fail", "n_pass", "per_layer_accuracy",
        "best_layer", "best_accuracy", "per_case",
    },
    "token_entropy": {
        "seq_len", "mean_entropy", "max_entropy", "final_token_entropy", "top_next_tokens",
    },
    "logprob_entropy": {
        "n_tokens", "mean_logprob", "perplexity", "min_token_logprob", "mean_top_entropy",
    },
    "self_consistency": {"n_samples", "consistency", "n_unique", "modal_answer", "gen_kwargs"},
    "verbalized_confidence": {"verbalized_confidence", "parsed", "raw_tail"},
    "cka": {"n_layers", "mean_offdiagonal_cka", "adjacent_layer_cka", "_caveat"},
    "mm_shap": {
        "mm_score", "media_score", "text_contribution", "probed_slots",
        "top_text_tokens", "_note",
        "has_image", "image_contribution", "image_score",
        "has_audio", "audio_contribution", "audio_score",
        "has_video", "video_contribution", "video_score",
    },
    "modality_ablation": {
        "n_cases_probed", "mode", "probed_slots", "_note", "per_case", "by_strategy",
        "n_probed_image", "ungrounded_rate_image", "ablation_mode_image",
        "n_probed_audio", "ungrounded_rate_audio", "ablation_mode_audio",
        "n_probed_video", "ungrounded_rate_video", "ablation_mode_video",
    },
    "loop_detect": {"n_trajectories", "n_with_loops", "per_case"},
    "ignored_obs": {"n_trajectories", "n_with_ignored_obs", "per_case"},
    "first_error_judge": {"n_trajectories", "judge", "per_case", "_caveat"},
    "counterfactual": {"n_trajectories", "per_case", "_caveat"},
    "trajectory_rubric": {
        "n_trajectories", "n_judged", "judge", "mode_counts", "per_case", "_caveat",
    },
    "reliability_probe": {
        "n_trajectories", "k", "n_graded_cases", "mean_success_rate", "frac_flaky",
        "per_case", "_caveat",
    },
    "tool_shap": {
        "n_trajectories", "tool_names", "exact", "runs_per_case", "per_case", "_caveat",
    },
    "pope": {"n", "unparsed", "accuracy", "precision", "recall", "f1", "yes_rate"},
    "chair": {"n", "chair_i", "chair_s"},
    "prompt_contrast": {"n_cases", "n_strategies", "n_unscored", "by_strategy"},
    "loop_contrast": {"n_cases", "n_strategies", "n_unscored", "by_strategy", "base_passes", "passes"},
}


def _between(value: float | int | None, lo: float, hi: float) -> bool:
    return value is not None and lo <= float(value) <= hi


def _check_attention(f: dict[str, Any]) -> None:
    assert f["num_layers"] == 3
    assert f["num_heads"] == 4
    assert f["seq_len"] == 5
    assert len(f["top_attended_tokens"]) == 5
    assert f["mean_attention_entropy"] >= 0
    assert f["n_cases_analyzed"] == len(f["per_case"]) == 1
    row = f["per_case"][0]
    assert _between(row["last_query_entropy"], 0, 1)
    assert "media_mass_mid" not in row  # text-only trace: no media column, not a 0.0


def _check_attention_rollout(f: dict[str, Any]) -> None:
    assert f["n_layers"] == 3
    assert f["seq_len"] == 5
    assert len(f["top_rollout_tokens"]) == 5


def _check_attention_sink(f: dict[str, Any]) -> None:
    assert f["n_layers"] == 3
    assert len(f["per_layer_sink"]) == 3
    assert _between(f["mean_sink_mass"], 0, 1)
    assert f["n_cases_analyzed"] == len(f["per_case"]) == 1
    row = f["per_case"][0]
    assert _between(row["sink_mass_mean"], 0, 1)
    assert _between(row["sink_peak_layer_frac"], 0, 1)


def _check_logit_lens(f: dict[str, Any]) -> None:
    assert f["n_layers"] == 4
    assert all(len(layer["top"]) == 3 for layer in f["per_layer_top"])
    assert len(f["per_case"]) == 1  # _STANDARD is a single case
    pc = f["per_case"][0]
    assert 0 <= pc["decision_frac"] <= 1
    assert _between(pc["final_top1_prob"], 0, 1)
    assert pc["late_drop"] >= 0


def _check_tuned_lens(f: dict[str, Any]) -> None:
    assert f["n_layers"] == 3  # FakeModel: 4 hidden-state entries = 3 premature + final
    assert len(f["fit_kl_per_layer"]) == 3 and all(k >= 0 for k in f["fit_kl_per_layer"])
    assert f["n_train_tokens"] == 5  # one short case: every position sampled
    pc = f["per_case"][0]
    assert 0 <= pc["tl_decision_frac"] <= 1
    assert _between(pc["tl_final_top1_prob"], 0, 1) and pc["tl_late_drop"] >= 0
    assert pc["tl_kl_mid"] >= 0


def _check_linear_probe(f: dict[str, Any]) -> None:
    assert f["n_layers"] == 4
    assert len(f["per_layer_accuracy"]) == 4
    assert f["n_fail"] == 8 and f["n_pass"] == 8
    assert _between(f["best_accuracy"], 0, 1)
    assert len(f["per_case"]) == 16
    assert all(_between(p["fail_prob_best_layer"], 0, 1) for p in f["per_case"])


def _check_token_entropy(f: dict[str, Any]) -> None:
    assert f["seq_len"] == 5
    assert f["max_entropy"] >= f["mean_entropy"] >= 0
    assert len(f["top_next_tokens"]) == 5


def _check_logprob_entropy(f: dict[str, Any]) -> None:
    assert f["n_tokens"] == 4
    assert f["perplexity"] > 1
    assert f["mean_top_entropy"] >= 0


def _check_self_consistency(f: dict[str, Any]) -> None:
    assert f["n_samples"] == 2
    assert _between(f["consistency"], 0, 1)
    assert f["n_unique"] >= 1
    # Sampling provenance must travel with the score that depends on it.
    assert isinstance(f["gen_kwargs"], dict)


def _check_verbalized_confidence(f: dict[str, Any]) -> None:
    assert f["parsed"] is True
    assert f["verbalized_confidence"] == 0.8


def _check_cka(f: dict[str, Any]) -> None:
    assert f["n_layers"] == 4
    assert len(f["adjacent_layer_cka"]) == 3
    assert _between(f["mean_offdiagonal_cka"], 0, 1)


def _check_mm_shap(f: dict[str, Any]) -> None:
    assert _between(f["mm_score"], 0, 1)
    assert f["has_image"] is False
    assert len(f["top_text_tokens"]) <= 4
    # A text-only case fills no slot: every per-slot field must read None, not
    # 0.0 — "no image in this case" is not "the image contributed nothing".
    assert f["probed_slots"] == []
    for slot in ("image", "audio", "video"):
        assert f[f"has_{slot}"] is False
        assert f[f"{slot}_contribution"] is None
        assert f[f"{slot}_score"] is None


def _check_modality_ablation(f: dict[str, Any]) -> None:
    assert f["n_cases_probed"] == 2
    assert f["probed_slots"] == ["audio"]
    assert f["n_probed_audio"] == 2
    # The model answers from the audio slot, so dropping it moves every answer.
    assert f["ungrounded_rate_audio"] == 0.0
    assert f["ablation_mode_audio"] == "drop"
    # Slots no case filled stay None rather than collapsing to a rate of 0.
    assert f["n_probed_image"] == 0 and f["ungrounded_rate_image"] is None
    assert all(row["grounded_in_audio"] is True for row in f["per_case"])
    assert set(f["by_strategy"]) == {"baseline", "without_audio"}


def _check_loop_detect(f: dict[str, Any]) -> None:
    assert f["n_trajectories"] == 1
    assert f["n_with_loops"] == 1
    assert f["per_case"][0]["has_loop"] is True


def _check_ignored_obs(f: dict[str, Any]) -> None:
    assert f["n_trajectories"] == 1
    assert f["n_with_ignored_obs"] == 1
    assert f["per_case"][0]["n_ignored"] == 1


def _check_first_error_judge(f: dict[str, Any]) -> None:
    assert f["n_trajectories"] == 1
    assert f["per_case"][0]["first_error_step"] == 2


def _check_counterfactual(f: dict[str, Any]) -> None:
    assert f["n_trajectories"] == 1
    assert f["per_case"][0]["most_influential_step"] is not None
    assert _between(f["per_case"][0]["most_influential_step"]["flip_rate"], 0, 1)


def _check_trajectory_rubric(f: dict[str, Any]) -> None:
    assert f["n_judged"] == 1
    entry = f["per_case"][0]
    assert entry["failure_mode"] == "FM-LOOP"
    assert entry["rubric_evidence_use"] == 0 and entry["rubric_tool_choice"] == 2
    assert entry["first_error_step"] == 3
    assert f["mode_counts"] == {"FM-LOOP": 1}


def _check_reliability_probe(f: dict[str, Any]) -> None:
    assert f["n_trajectories"] == 1
    entry = f["per_case"][0]
    assert entry["n_runs"] == 3 and entry["n_pass"] == 2
    assert entry["pass_at_k"] == 1 and entry["pass_all_k"] == 0 and entry["flaky"] == 1
    assert _between(entry["answer_agreement"], 0, 1)
    assert entry["n_tool_calls_std"] > 0  # the fail run used a different sequence


def _check_tool_shap(f: dict[str, Any]) -> None:
    assert f["exact"] is True and f["runs_per_case"] == 4  # 2 tools -> 2^2 subsets
    entry = f["per_case"][0]
    # passing depends only on zoom -> exact Shapley puts ALL outcome mass on it
    assert entry["shap_outcome_zoom"] == 1.0
    assert entry["shap_outcome_detect"] == 0.0
    assert entry["baseline_pass"] == 1 and entry["no_tools_pass"] == 0
    assert entry["tools_needed"] == 1
    assert entry["shap_answer_zoom"] > entry["shap_answer_detect"]


def _check_pope(f: dict[str, Any]) -> None:
    assert f["n"] == 2
    assert f["unparsed"] == 0
    assert f["accuracy"] == 1.0
    assert f["f1"] == 1.0


def _check_chair(f: dict[str, Any]) -> None:
    assert f["n"] == 1
    assert f["chair_i"] == 0.0
    assert f["chair_s"] == 0.0


def _check_loop_contrast(f: dict[str, Any]) -> None:
    assert f["n_cases"] == 1 and f["n_unscored"] == 0
    # the run's own count (3) is the baseline; the four other counts are named by count
    assert f["base_passes"] == 3 and f["n_strategies"] == 5
    assert f["passes"] == {"baseline": 3, "p1": 1, "p2": 2, "p4": 4, "p5": 5}
    assert set(f["by_strategy"]) == set(f["passes"])
    # "yes" at every count satisfies the gold-yes rubric, and the answer never moves
    assert all(set(v.values()) == {1.0} for v in f["by_strategy"].values())
    assert f["per_case"][0]["pass_sensitivity"] == 0.0


def _check_prompt_contrast(f: dict[str, Any]) -> None:
    assert f["n_cases"] == 1
    assert f["n_strategies"] == 3
    assert f["n_unscored"] == 0
    # "yes" under every strategy satisfies the gold-yes rubric.
    assert f["success_rate_baseline"] == 1.0
    assert all(v == {} or set(v.values()) == {1.0} for v in f["by_strategy"].values())
    assert f["n_fixed_by_sensitive"] == 0 and f["n_broken_by_sensitive"] == 0


_EXPECTED_TEXT_PROBE_KEYS: dict[str, set[str]] = {
    "selfcheck_consistency": {"n_cases", "n_samples", "gen_kwargs", "mean_inconsistency", "per_case"},
    "format_sensitivity": {"n_cases", "n_scored", "mean_flip_rate", "modal_letter_histogram", "per_case"},
    "cot_faithfulness": {"n_cases", "truncation_fracs", "mean_early_match_rate", "mean_cot_effect", "per_case"},
    "layer_contrast": {"n_cases", "n_layers", "pos", "per_case"},
    "context_shap": {"n_cases", "granularity", "n_samples", "mean_context_dependence", "per_case"},
    "calibration": {"n_cases", "n_bins", "logprob_channel", "verbalized_channel", "per_case"},
}
_EXPECTED_FINDING_KEYS.update(_EXPECTED_TEXT_PROBE_KEYS)


def _check_unit_interval(value, name):
    assert value is None or 0.0 <= value <= 1.0, f"{name} out of [0,1]: {value}"


def _check_selfcheck(f):
    _check_unit_interval(f.get("mean_inconsistency"), "mean_inconsistency")
    assert f["n_cases"] >= 1 and isinstance(f["per_case"], list)


def _check_format_sensitivity(f):
    _check_unit_interval(f.get("mean_flip_rate"), "mean_flip_rate")
    for entry in f["per_case"]:
        _check_unit_interval(entry.get("positional_bias"), "positional_bias")


def _check_cot_faithfulness(f):
    _check_unit_interval(f.get("mean_early_match_rate"), "mean_early_match_rate")
    _check_unit_interval(f.get("mean_cot_effect"), "mean_cot_effect")


def _check_layer_contrast(f):
    assert f["n_layers"] >= 2
    for entry in f["per_case"]:
        assert entry["jsd_max"] >= 0.0
        _check_unit_interval(entry.get("layer_agreement_frac"), "layer_agreement_frac")


def _check_context_shap(f):
    _check_unit_interval(f.get("mean_context_dependence"), "mean_context_dependence")
    for entry in f["per_case"]:
        if "top_chunk_share" in entry:
            _check_unit_interval(entry["top_chunk_share"], "top_chunk_share")


def _check_calibration(f):
    for channel in ("logprob_channel", "verbalized_channel"):
        _check_unit_interval(f[channel].get("ece"), f"{channel}.ece")
    assert f["n_bins"] >= 2


_EXPECTED_REASONING_PROBE_KEYS: dict[str, set[str]] = {
    "answer_extraction_audit": {
        "n_cases", "n_gradable", "n_labelled_fail", "n_extraction_suspect",
        "suspect_rate", "per_case", "_caveat",
    },
    "termination_audit": {
        "n_cases", "class_counts", "clean_rate", "truncation_rate",
        "degenerate_rate", "per_case", "_caveat",
    },
    "arith_audit": {
        "n_cases", "n_with_equations", "n_wrong_answers", "computation_slip_rate",
        "chain_break_rate", "per_case", "_caveat",
    },
    "self_repair": {
        "n_cases", "n_graded", "repair_rate", "damage_rate", "net_revision_gain",
        "detection_accuracy", "per_case", "_caveat",
    },
    "step_rollout_value": {
        "n_cases", "n_scored", "n_rollouts", "gen_kwargs", "mean_initial_value",
        "per_case", "_caveat",
    },
    "knowledge_reasoning_split": {
        "n_cases", "n_scored", "knowledge_deficit_share", "reasoning_deficit_share",
        "decomposition_gain", "per_case", "_caveat",
    },
    "contamination_score": {
        "n_cases", "n_scored", "dataset_name", "mean_guided_overlap",
        "mean_guided_gain", "verbatim_flag_rate", "per_case", "_caveat",
    },
    "perturbation_battery": {
        "n_cases", "n_scored", "perturbations", "mean_invariance_break_rate",
        "mean_sensitivity_rate", "per_case", "_caveat",
    },
    "coverage_verification_gap": {
        "n_cases", "n_scored", "k", "mean_pass_at_k", "mean_majority_correct",
        "coverage_gap_rate", "degenerate_sampling", "per_case", "_caveat",
    },
}
_EXPECTED_FINDING_KEYS.update(_EXPECTED_REASONING_PROBE_KEYS)


def _check_answer_extraction_audit(f):
    _check_unit_interval(f.get("suspect_rate"), "suspect_rate")
    assert f["n_gradable"] <= f["n_cases"]


def _check_termination_audit(f):
    _check_unit_interval(f.get("clean_rate"), "clean_rate")
    assert sum(f["class_counts"].values()) == f["n_cases"]


def _check_arith_audit(f):
    _check_unit_interval(f.get("computation_slip_rate"), "computation_slip_rate")
    _check_unit_interval(f.get("chain_break_rate"), "chain_break_rate")
    # the slip in the fixture (5+3=9) must be caught and must explain the answer
    slip = [c for c in f["per_case"] if c.get("error_class") == "computation_slip"]
    assert slip and slip[0]["slip_explains_final"] == 1


def _check_self_repair(f):
    _check_unit_interval(f.get("repair_rate"), "repair_rate")
    _check_unit_interval(f.get("damage_rate"), "damage_rate")
    # damage is the column that decides deployment: it must be reported, and the
    # fixture carries a PASS case precisely so it is measurable
    assert "damage_rate" in f and f["n_baseline_pass"] >= 1


def _check_step_rollout_value(f):
    # trajectories live at findings level; a numeric vector in a per-case row
    # would read as a signal and reach no statistic (contract: PerCaseRow)
    for entry in f["per_case"]:
        assert "step_values" not in entry
    for values in f.get("step_values_by_case", {}).values():
        for value in values:
            _check_unit_interval(value, "step_value")


def _check_knowledge_reasoning_split(f):
    for key in ("knowledge_deficit_share", "reasoning_deficit_share"):
        _check_unit_interval(f.get(key), key)


def _check_contamination_score(f):
    _check_unit_interval(f.get("mean_guided_overlap"), "mean_guided_overlap")
    _check_unit_interval(f.get("verbatim_flag_rate"), "verbatim_flag_rate")


def _check_perturbation_battery(f):
    _check_unit_interval(f.get("mean_invariance_break_rate"), "mean_invariance_break_rate")
    _check_unit_interval(f.get("mean_sensitivity_rate"), "mean_sensitivity_rate")


def _check_coverage_verification_gap(f):
    _check_unit_interval(f.get("mean_pass_at_k"), "mean_pass_at_k")
    _check_unit_interval(f.get("coverage_gap_rate"), "coverage_gap_rate")
    assert isinstance(f["degenerate_sampling"], bool)


_FINDING_INVARIANTS: dict[str, Callable[[dict[str, Any]], None]] = {
    "attention": _check_attention,
    "attention_rollout": _check_attention_rollout,
    "attention_sink": _check_attention_sink,
    "logit_lens": _check_logit_lens,
    "tuned_lens": _check_tuned_lens,
    "linear_probe": _check_linear_probe,
    "token_entropy": _check_token_entropy,
    "logprob_entropy": _check_logprob_entropy,
    "self_consistency": _check_self_consistency,
    "verbalized_confidence": _check_verbalized_confidence,
    "cka": _check_cka,
    "mm_shap": _check_mm_shap,
    "modality_ablation": _check_modality_ablation,
    "loop_detect": _check_loop_detect,
    "ignored_obs": _check_ignored_obs,
    "first_error_judge": _check_first_error_judge,
    "counterfactual": _check_counterfactual,
    "trajectory_rubric": _check_trajectory_rubric,
    "reliability_probe": _check_reliability_probe,
    "tool_shap": _check_tool_shap,
    "pope": _check_pope,
    "chair": _check_chair,
    "prompt_contrast": _check_prompt_contrast,
    "loop_contrast": _check_loop_contrast,
    "selfcheck_consistency": _check_selfcheck,
    "format_sensitivity": _check_format_sensitivity,
    "cot_faithfulness": _check_cot_faithfulness,
    "layer_contrast": _check_layer_contrast,
    "context_shap": _check_context_shap,
    "calibration": _check_calibration,
    "answer_extraction_audit": _check_answer_extraction_audit,
    "termination_audit": _check_termination_audit,
    "arith_audit": _check_arith_audit,
    "self_repair": _check_self_repair,
    "step_rollout_value": _check_step_rollout_value,
    "knowledge_reasoning_split": _check_knowledge_reasoning_split,
    "contamination_score": _check_contamination_score,
    "perturbation_battery": _check_perturbation_battery,
    "coverage_verification_gap": _check_coverage_verification_gap,
}


# ── suite 4: Stage-2 stubs ─────────────────────────────────────────────────────
# These analyzers are fully registered and their class contracts are sound, but
# _run raises NotImplementedError. When you implement one, move it to _RUNNABLE.
_STUBS: list[tuple[Any, Any, Any]] = [
    # OPERA and VCD are image-only stubs; _FULL satisfies their capability check
    # (ATTENTION and LOGITS respectively), so _run is reached and raises.
    (OPERAAnalyzer(), _FULL, _STANDARD),
    (VCDAnalyzer(),   _FULL, _STANDARD),
]
_STUBS_IDS = [a.name for a, _, _ in _STUBS]


# A minimal edit for constructing the weight-edit analyzers (never applied here).
_WEIGHT_EDIT = WeightEdit([TensorEdit.rank_one("layers.0.mlp.down_proj.weight", [1.0, 0.0], 1.0)])

_CLASS_FACTORIES: dict[str, Callable[[], Any]] = {
    "counterfactual": lambda: CounterfactualReplay(
        rerun_fn=lambda traj, idx, seed: True,
        n_replays=2,
    ),
    "chair": lambda: CHAIRAnalyzer(object_vocab=["dog", "cat"]),
    "reliability_probe": lambda: ReliabilityProbe(runs_fn=lambda case, k: [], k=2),
    "tool_shap": lambda: ToolShap(
        run_with_tools=lambda case, names: None, tool_names=["a"]
    ),
    "trajectory_rubric": lambda: TrajectoryRubricJudge(judge=_RUBRIC_JUDGE),
    "weight_edit_structure": lambda: WeightEditStructure(edit=_WEIGHT_EDIT),
    "weight_edit_audit": lambda: WeightEditAudit(edit=_WEIGHT_EDIT),
    "weight_edit_continuation_audit": lambda: WeightEditContinuationAudit(edit=_WEIGHT_EDIT),
}


def _make_analyzer(cls):
    return _CLASS_FACTORIES.get(cls.name, cls)()


# ══════════════════════════════════════════════════════════════════════════════
# Coverage sentinel — fails when a newly registered analyzer is not yet placed
# ══════════════════════════════════════════════════════════════════════════════

def test_contract_coverage_is_complete():
    """Every registered analyzer must appear in _RUNNABLE, _STUBS, or _SKIPPED_REASON."""
    covered = (
        {a.name for a, _, _ in _RUNNABLE}
        | {a.name for a, _, _ in _STUBS}
        | set(_SKIPPED_REASON)
    )
    uncovered = set(registry.analyzers.list()) - covered
    assert not uncovered, (
        f"Add these to _RUNNABLE, _STUBS, or _SKIPPED_REASON: {sorted(uncovered)}"
    )


def test_runnable_analyzers_have_behavior_contracts():
    """Every runnable analyzer must declare stable findings keys and invariants."""
    runnable = {a.name for a, _, _ in _RUNNABLE}
    missing_key_contract = runnable - set(_EXPECTED_FINDING_KEYS)
    missing_invariant = runnable - set(_FINDING_INVARIANTS)
    assert not missing_key_contract, (
        f"Add expected findings keys for: {sorted(missing_key_contract)}"
    )
    assert not missing_invariant, (
        f"Add findings invariants for: {sorted(missing_invariant)}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Suite 1 · CLASS METADATA  (all 26 registered analyzers)
# ══════════════════════════════════════════════════════════════════════════════

_ALL_CLASSES = list(registry.analyzers.all().values())
_ALL_NAMES   = list(registry.analyzers.all().keys())


@pytest.mark.parametrize("cls", _ALL_CLASSES, ids=_ALL_NAMES)
def test_name_is_nonempty_string(cls):
    assert isinstance(cls.name, str) and cls.name


@pytest.mark.parametrize("cls", _ALL_CLASSES, ids=_ALL_NAMES)
def test_requires_is_frozenset_of_capabilities(cls):
    assert isinstance(cls.requires, frozenset)
    assert all(isinstance(c, Capability) for c in cls.requires)


@pytest.mark.parametrize("cls", _ALL_CLASSES, ids=_ALL_NAMES)
def test_applies_to_modalities_is_nonempty_frozenset(cls):
    assert isinstance(cls.applies_to_modalities, frozenset)
    assert cls.applies_to_modalities


@pytest.mark.parametrize("cls", _ALL_CLASSES, ids=_ALL_NAMES)
def test_registered_under_own_name(cls):
    assert registry.analyzers.get(cls.name) is cls


@pytest.mark.parametrize("cls", _ALL_CLASSES, ids=_ALL_NAMES)
def test_sklearn_params_roundtrip(cls):
    inst = _make_analyzer(cls)
    params = inst.get_params()
    assert isinstance(params, dict)
    returned = inst.set_params(**params)
    assert returned is inst
    assert inst.get_params() == params


# ══════════════════════════════════════════════════════════════════════════════
# Suite 2 · RESULT CONTRACT  (runnable analyzers)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("analyzer,model,data", _RUNNABLE, ids=_RUNNABLE_IDS)
def test_run_returns_result_instance(analyzer, model, data):
    assert isinstance(analyzer.run(model, data), Result)


@pytest.mark.parametrize("analyzer,model,data", _RUNNABLE, ids=_RUNNABLE_IDS)
def test_result_analyzer_field_matches_name(analyzer, model, data):
    assert analyzer.run(model, data).analyzer == analyzer.name


@pytest.mark.parametrize("analyzer,model,data", _RUNNABLE, ids=_RUNNABLE_IDS)
def test_result_model_field_is_string(analyzer, model, data):
    assert isinstance(analyzer.run(model, data).model, str)


@pytest.mark.parametrize("analyzer,model,data", _RUNNABLE, ids=_RUNNABLE_IDS)
def test_findings_is_dict(analyzer, model, data):
    assert isinstance(analyzer.run(model, data).findings, dict)


@pytest.mark.parametrize("analyzer,model,data", _RUNNABLE, ids=_RUNNABLE_IDS)
def test_findings_is_json_serialisable(analyzer, model, data):
    json.dumps(analyzer.run(model, data).findings)  # must not raise


@pytest.mark.parametrize("analyzer,model,data", _RUNNABLE, ids=_RUNNABLE_IDS)
def test_findings_match_behavior_contract(analyzer, model, data):
    result = analyzer.run(model, data)
    expected = _EXPECTED_FINDING_KEYS[analyzer.name]
    missing = expected - set(result.findings)
    assert not missing, f"{analyzer.name} missing findings keys: {sorted(missing)}"
    _FINDING_INVARIANTS[analyzer.name](result.findings)


@pytest.mark.parametrize("analyzer,model,data", _RUNNABLE, ids=_RUNNABLE_IDS)
def test_to_dict_has_expected_keys(analyzer, model, data):
    required = {"analyzer", "model", "findings", "metadata", "n_cases"}
    assert required <= analyzer.run(model, data).to_dict().keys()


@pytest.mark.parametrize("analyzer,model,data", _RUNNABLE, ids=_RUNNABLE_IDS)
def test_to_json_round_trips(analyzer, model, data):
    result = analyzer.run(model, data)
    parsed = json.loads(result.to_json())
    assert parsed["analyzer"] == analyzer.name


@pytest.mark.parametrize("analyzer,model,data", _RUNNABLE, ids=_RUNNABLE_IDS)
def test_summary_returns_string(analyzer, model, data):
    assert isinstance(analyzer.run(model, data).summary(), str)


# ══════════════════════════════════════════════════════════════════════════════
# Suite 3 · CAPABILITY GATING  (all analyzers with non-empty requires)
# ══════════════════════════════════════════════════════════════════════════════

_CAP_GATED   = [cls for cls in _ALL_CLASSES if cls.requires]
_CAP_GATED_IDS = [cls.name for cls in _CAP_GATED]
_NO_CAP = FakeModel(capabilities=frozenset())


@pytest.mark.parametrize("cls", _CAP_GATED, ids=_CAP_GATED_IDS)
def test_capability_error_when_model_has_no_caps(cls):
    with pytest.raises(CapabilityError):
        _make_analyzer(cls).run(_NO_CAP, _STANDARD)


# ══════════════════════════════════════════════════════════════════════════════
# Suite 4 · STUB TRACKING  (Stage-2 NotImplementedError analyzers)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("analyzer,model,data", _STUBS, ids=_STUBS_IDS)
def test_stub_raises_not_implemented(analyzer, model, data):
    """Stubs raise NotImplementedError until Stage-2 work is done.

    If this fails because you implemented an analyzer, move it from _STUBS to
    _RUNNABLE and add it to the result-contract suite above.
    """
    with pytest.raises(NotImplementedError):
        analyzer.run(model, data)
