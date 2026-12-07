"""Routing of the white-box intervention analyzers (knockout, causal trace, gradients, lenses).

Two guarantees:

* every analyzer a routing table names is actually registered — a misspelt
  name is silently dropped by ``select`` (the video list carried
  ``"relative_attn"`` for months), so the table must be checked, not trusted;
* a white-box VLM/ALM gets the new analyzers in its priority list and when an
  M3 hypothesis names the mechanism they test, while a black-box model never
  sees them.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")  # the attention analyzers register only with torch

import evalrx.analyzers  # noqa: F401,E402 - populate the registry
from evalrx.core.capability import Capability  # noqa: E402
from evalrx.core.case import CaseBatch, FailureCase, Inputs  # noqa: E402
from evalrx.core.registry import registry  # noqa: E402
from evalrx.eval_agent.stages.probe import (  # noqa: E402
    _ARCH_PRIORITY,
    _FAILURE_MODE_TO_ANALYZERS,
    _SLOT_PRIORITY,
    StrategyProbe,
)
from tests.conftest import FakeModel  # noqa: E402

WRITE_SIDE = {"attention_knockout", "attention_sensitivity", "causal_trace", "attribution_patching",
              "path_patching", "gradcam", "generic_attention", "head_attribution", "tuned_lens",
              "patchscope", "attention_temperature", "embed_lens"}
_WHITE_BOX = {Capability.GENERATE, Capability.LOGITS, Capability.LOGPROBS,
              Capability.ATTENTION, Capability.HIDDEN_STATES, Capability.GRADIENTS}


def _image_batch() -> CaseBatch:
    return CaseBatch([FailureCase(inputs=Inputs(prompt="Is there a dog?", image="dog.png"))])


def _audio_batch() -> CaseBatch:
    return CaseBatch([FailureCase(inputs=Inputs(prompt="What do you hear?", audio="a.wav"))])


def test_every_routed_analyzer_is_registered():
    registered = set(registry.analyzers.list())
    tables = {
        **{f"failure_mode:{k}": v for k, v in _FAILURE_MODE_TO_ANALYZERS.items()},
        **{f"slot:{k}": v for k, v in _SLOT_PRIORITY.items()},
        **{f"architecture:{k.value}": v for k, v in _ARCH_PRIORITY.items()},
    }
    unknown = {where: sorted(set(names) - registered) for where, names in tables.items()
               if set(names) - registered}
    assert not unknown, f"routing tables name unregistered analyzers: {unknown}"


def test_every_write_side_analyzer_is_routed_somewhere():
    routed = {name for names in _FAILURE_MODE_TO_ANALYZERS.values() for name in names}
    routed |= {name for names in _SLOT_PRIORITY.values() for name in names}
    assert WRITE_SIDE <= routed


def test_white_box_vlm_ranks_knockout_right_after_modality_ablation():
    vlm = FakeModel(capabilities=_WHITE_BOX, modalities={"text", "image"})
    ranked = StrategyProbe().select(vlm, data=_image_batch())
    assert ranked.index("attention_knockout") == ranked.index("modality_ablation") + 1
    assert WRITE_SIDE - {"tuned_lens", "head_attribution", "patchscope"} <= set(
        ranked[: len(_SLOT_PRIORITY["image"]) + 2])


def test_white_box_alm_gets_the_audio_interventions():
    alm = FakeModel(capabilities=_WHITE_BOX, modalities={"text", "audio"})
    ranked = StrategyProbe().select(alm, data=_audio_batch())
    assert ranked.index("attention_knockout") == ranked.index("modality_ablation") + 1
    assert "gradcam" not in ranked  # image-only: starved on an audio batch


@pytest.mark.parametrize("mode, first", [
    ("visual_neglect", "attention_knockout"),
    ("language_prior_bias", "prompt_contrast"),
    ("insufficient_visual_attention", "attention_sensitivity"),
    ("visual_information_loss", "causal_trace"),
    ("mislocalized_attention", "gradcam"),
    ("late_suppression", "tuned_lens"),
])
def test_m3_failure_modes_promote_the_analyzer_that_tests_them(mode, first):
    vlm = FakeModel(capabilities=_WHITE_BOX, modalities={"text", "image"})
    ranked = StrategyProbe().select(vlm, data=_image_batch(), hint_failure_modes=[mode])
    assert ranked[0] == first
    assert set(_FAILURE_MODE_TO_ANALYZERS[mode]) & set(ranked) <= set(ranked[: len(_FAILURE_MODE_TO_ANALYZERS[mode])])


def test_language_prior_bias_now_reaches_the_media_interventions():
    assert {"attention_knockout", "attention_sensitivity"} <= set(_FAILURE_MODE_TO_ANALYZERS["language_prior_bias"])


def test_black_box_model_is_never_offered_write_side_analyzers():
    api = FakeModel(capabilities={Capability.GENERATE, Capability.LOGPROBS},
                    modalities={"text", "image"})
    ranked = StrategyProbe().select(api, data=_image_batch(), hint_failure_modes=["visual_neglect"])
    assert not WRITE_SIDE & set(ranked)


def test_m3_prompt_lists_the_white_box_tags():
    from evalrx.eval_agent.prompts import diagnosis

    text = " ".join(str(v) for v in vars(diagnosis).values() if isinstance(v, str))
    for tag in ("visual_neglect", "insufficient_visual_attention", "visual_information_loss",
                "mislocalized_attention", "late_suppression"):
        assert tag in text and tag in _FAILURE_MODE_TO_ANALYZERS


# ----------------------------------------------------------------------
# Architecture probes: a looped block, expert routing
# ----------------------------------------------------------------------

LOOP_PROBES = ["loop_contrast", "pass_lens", "pass_patching"]
ROUTING_PROBES = ["router_usage", "expert_knockout", "routing_patching"]
_LOOPED_MOE = _WHITE_BOX | {Capability.LOOP_PASSES, Capability.ROUTING}


def test_a_looped_moe_vlm_sees_its_architecture_probes_in_a_capped_listing():
    model = FakeModel(capabilities=_LOOPED_MOE, modalities={"text", "image"})
    ranked = StrategyProbe().select(model, data=_image_batch())
    plain = StrategyProbe().select(FakeModel(capabilities=_WHITE_BOX, modalities={"text", "image"}),
                                   data=_image_batch())
    # the slot ranking keeps its first place and its order
    assert ranked[0:12:2] == plain[:6]
    assert [name for name in ranked if name not in LOOP_PROBES + ROUTING_PROBES] == plain
    # one probe of each capability in turn, alternating with the slot ranking from the second place
    assert ranked[1:12:2] == ["loop_contrast", "router_usage", "pass_lens", "expert_knockout",
                              "pass_patching", "routing_patching"]
    assert set(LOOP_PROBES + ROUTING_PROBES) <= set(ranked[:12])  # list_probes shows 12 by default


def test_a_cap_of_six_keeps_both_the_slot_probes_and_the_architecture_probes():
    model = FakeModel(capabilities=_LOOPED_MOE, modalities={"text", "image"})
    ranked = StrategyProbe().select(model, max_analyzers=6, data=_image_batch())
    plain = StrategyProbe().select(FakeModel(capabilities=_WHITE_BOX, modalities={"text", "image"}),
                                   max_analyzers=3, data=_image_batch())
    assert ranked == [plain[0], "loop_contrast", plain[1], "router_usage", plain[2], "pass_lens"]


def test_a_looped_text_model_keeps_the_hygiene_audit_first_and_gets_no_routing_probe():
    looped = FakeModel(capabilities=_WHITE_BOX | {Capability.LOOP_PASSES})
    ranked = StrategyProbe().select(looped)
    assert ranked[:6] == ["answer_extraction_audit", "loop_contrast", "termination_audit", "pass_lens",
                          "arith_audit", "pass_patching"]
    assert not set(ROUTING_PROBES) & set(ranked)


def test_a_model_without_the_capability_is_never_offered_the_architecture_probes():
    vlm = FakeModel(capabilities=_WHITE_BOX, modalities={"text", "image"})
    ranked = StrategyProbe().select(vlm, data=_image_batch(),
                                    hint_failure_modes=["unsettled_iteration", "expert_misrouting"])
    assert not set(LOOP_PROBES + ROUTING_PROBES) & set(ranked)
    routed = FakeModel(capabilities=_WHITE_BOX | {Capability.ROUTING}, modalities={"text", "image"})
    ranked = StrategyProbe().select(routed, data=_image_batch())
    assert ranked[1:6:2] == ROUTING_PROBES and not set(LOOP_PROBES) & set(ranked)


def test_routing_patching_is_not_offered_on_a_batch_without_media():
    model = FakeModel(capabilities=_LOOPED_MOE, modalities={"text", "image"})
    text = CaseBatch([FailureCase(inputs=Inputs(prompt="2 + 2 = ?"))])
    ranked = StrategyProbe().select(model, data=text)
    assert "routing_patching" in ranked  # no media slot filled is no evidence: nothing is dropped
    text_only = FakeModel(capabilities=_LOOPED_MOE)
    assert "routing_patching" not in StrategyProbe().select(text_only, data=text)


def test_a_pinned_list_is_not_widened_by_the_architecture_probes():
    model = FakeModel(capabilities=_LOOPED_MOE, modalities={"text", "image"})
    pinned = StrategyProbe(priority_override={"vlm": ["modality_ablation", "prompt_contrast"]})
    assert pinned.select(model, data=_image_batch()) == ["modality_ablation", "prompt_contrast"]


@pytest.mark.parametrize("mode, first", [
    ("unsettled_iteration", "loop_contrast"),
    ("over_iteration", "pass_lens"),
    ("expert_misrouting", "router_usage"),
    ("expert_dependence", "expert_knockout"),
    ("media_misrouting", "routing_patching"),
])
def test_m3_architecture_modes_promote_the_analyzer_that_tests_them(mode, first):
    model = FakeModel(capabilities=_LOOPED_MOE, modalities={"text", "image"})
    ranked = StrategyProbe().select(model, data=_image_batch(), hint_failure_modes=[mode])
    assert ranked[: len(_FAILURE_MODE_TO_ANALYZERS[mode])] == _FAILURE_MODE_TO_ANALYZERS[mode]
    assert ranked[0] == first


def test_m3_prompt_lists_the_architecture_tags():
    from evalrx.eval_agent.prompts import diagnosis

    text = " ".join(str(v) for v in vars(diagnosis).values() if isinstance(v, str))
    for tag in ("unsettled_iteration", "over_iteration", "expert_misrouting", "expert_dependence",
                "media_misrouting"):
        assert tag in text and tag in _FAILURE_MODE_TO_ANALYZERS


def test_every_architecture_probe_is_reachable_from_a_failure_mode():
    routed = {name for names in _FAILURE_MODE_TO_ANALYZERS.values() for name in names}
    assert {name for names in _ARCH_PRIORITY.values() for name in names} <= routed
