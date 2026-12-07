"""The probe catalog asks the triage's pre-run check before it offers a probe.

Capabilities say what a backend can capture. They do not say that the attention can be edited,
that the heads split, that a residual write is complete on this decoder, or that an analysis's
settings fit the model: an analyzer refuses those at its first case. The triage controller asks
before it spends anything (``triage.executor.gate``); the judge-driven M1 used to list such
probes as runnable, and a judge that chose them lost a decision.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import evalrx.analyzers  # noqa: F401,E402 - populate the registry
from evalrx.core.capability import Capability  # noqa: E402
from evalrx.core.case import CaseBatch, FailureCase, Inputs, Label  # noqa: E402
from evalrx.core.registry import registry  # noqa: E402
from evalrx.core.spec import AttnSemantics  # noqa: E402
from evalrx.eval_agent.stages.probe import get_analyzer_catalog  # noqa: E402
from evalrx.eval_agent.stages.probe_agent import ProbeAgent  # noqa: E402
from evalrx.eval_agent.triage.executor import gate, model_gap  # noqa: E402
from evalrx.probing import ProbeRouter, availability, pre_run_gap, probe_specs, spec_for  # noqa: E402
from tests.conftest import FakeModel  # noqa: E402
from tests.tiny_whitebox import HAS_INKLING_LOOP, TinyVLM, image  # noqa: E402

TAPS = ("attention_knockout", "attention_sensitivity", "attention_temperature", "generic_attention")


def _batch() -> CaseBatch:
    return CaseBatch([FailureCase(inputs=Inputs(prompt=f"what is shown {i}", image=image(i)),
                                  label=Label.FAIL if i % 2 else Label.PASS) for i in range(4)])


def test_attention_edits_are_not_offered_where_the_attention_cannot_be_edited():
    model = TinyVLM("qwen2_5_vl", attn_semantics=AttnSemantics.UNVERIFIED)
    batch = _batch()
    for name in TAPS:
        verdict = availability(spec_for(name), model, batch)
        assert not verdict.available and verdict.codes == ("capability",)
        assert "declares attn_semantics='unverified'" in verdict.missing[0]
        # the very sentence the triage controller refuses the step with
        assert verdict.missing[0] == gate(registry.analyzers.get(name)(), model, batch)
    # a read of the same maps stays: only the edit needs a token matrix
    assert availability(spec_for("attention"), model, batch).available
    editable = TinyVLM("qwen2_5_vl")
    assert all(availability(spec_for(name), editable, batch).available for name in TAPS)
    assert model.n_forwards == 0 and editable.n_forwards == 0   # asked of the modules, nothing ran


def test_the_listing_the_judge_reads_leaves_them_out_and_says_why_when_asked_for_them():
    model = TinyVLM("qwen2_5_vl", attn_semantics=AttnSemantics.UNVERIFIED)
    route = ProbeRouter().route(model, _batch())
    assert not set(TAPS) & set(route.names) and "modality_ablation" in route.names
    assert not route.unavailable   # an unfiltered request does not list what it did not point at
    asked = ProbeRouter().route(model, _batch(), failure_modes=["visual_neglect"])
    assert "attn_semantics='unverified'" in asked.unavailable["attention_knockout"][0]
    assert "causal_trace" in asked.names


def test_the_probe_agent_does_not_offer_them_to_its_judge_either():
    model = TinyVLM("qwen2_5_vl", attn_semantics=AttnSemantics.UNVERIFIED)
    catalog = get_analyzer_catalog(model)
    assert set(TAPS) <= set(catalog)                       # capability matching lets them through
    offered = ProbeAgent()._offerable(catalog, _batch(), model)
    assert not set(TAPS) & set(offered) and "attention" in offered


def test_a_routing_write_is_not_offered_where_the_router_leaves_the_choice_to_its_layer():
    model = TinyVLM("qwen3_moe")
    model._loaded[0].model.layers[1].mlp.gate = torch.nn.Linear(32, 8, bias=False)
    batch = _batch()
    for name in ("expert_knockout", "routing_patching"):
        verdict = availability(spec_for(name), model, batch)
        assert not verdict.available and "bare linear layer" in verdict.missing[0]
    assert availability(spec_for("router_usage"), model, batch).available
    assert model.n_forwards == 0


@pytest.mark.skipif(not HAS_INKLING_LOOP, reason="transformers has no Inkling 2 loop class")
def test_a_setting_the_model_cannot_run_and_heads_that_do_not_split_are_reported_too():
    model = TinyVLM("inkling2_loop")
    batch = _batch()
    assert availability(spec_for("pass_patching"), model, batch).available
    with model.at_loop_passes(min(model.loop_choices())):   # the default donor is one pass fewer
        verdict = availability(spec_for("pass_patching"), model, batch)
        assert not verdict.available and verdict.missing[0] == pre_run_gap("pass_patching", model)
        assert verdict.missing[0] == gate(registry.analyzers.get("pass_patching")(), model, batch)
    heads = availability(spec_for("path_patching"), model, batch)
    assert not heads.available
    assert heads.missing[0] == gate(registry.analyzers.get("path_patching")(), model, batch)


def test_every_probe_gets_the_triage_gates_verdict_on_a_real_stack():
    """One rule for both controllers: whatever the capability check lets through, the catalog
    says what ``model_gap`` says of the analyzer with its default settings."""
    model = TinyVLM("qwen2_5_vl", attn_semantics=AttnSemantics.UNVERIFIED)
    have = {c.value for c in model.capabilities}
    checked = 0
    for name, spec in probe_specs().items():
        if not spec.implemented or not set(spec.requires) <= have:
            continue
        try:
            analyzer = registry.analyzers.get(name)()
        except Exception:  # noqa: BLE001 - needs an argument of its own (chair: a vocabulary)
            continue
        assert pre_run_gap(name, model) == model_gap(analyzer, model), name
        checked += 1
    assert checked > 20


def test_a_model_with_no_module_behind_it_loses_nothing():
    """The check refuses on what it finds, never on what it cannot see: a black-box or scripted
    model has no stack to ask, and its listing is what the capabilities give."""
    model = FakeModel(capabilities={Capability.GENERATE, Capability.LOGITS, Capability.LOGPROBS,
                                    Capability.ATTENTION, Capability.HIDDEN_STATES, Capability.GRADIENTS},
                      modalities={"text", "image"})
    assert all(pre_run_gap(name, model) is None for name in registry.analyzers.list())
    assert pre_run_gap("attention_knockout", None) is None and pre_run_gap("no_such_probe", model) is None
    # a capability the model lacks is the capability check's to report, once
    verdict = availability(spec_for("expert_knockout"), model)
    assert verdict.codes == ("capability",) and "routing" in verdict.missing[0]


def test_a_class_answers_for_everything_but_its_settings():
    model = TinyVLM("qwen2_5_vl", attn_semantics=AttnSemantics.UNVERIFIED)
    assert "attn_semantics='unverified'" in model_gap(registry.analyzers.get("attention_knockout"), model)
    routed = TinyVLM("qwen3_moe")
    routed._loaded[0].model.layers[1].mlp.gate = torch.nn.Linear(32, 8, bias=False)
    knockout = registry.analyzers.get("expert_knockout")
    assert model_gap(knockout, routed) is None                     # config_gap is an instance's
    assert "bare linear layer" in model_gap(knockout(), routed)
