"""White-box reads and edits are addressed by execution step.

A looped decoder runs a block of its layers several times per forward, so a
layer module of the block stands for several points of the computation. The
tests here use a real Dory at toy size (6 modules = 2 input + 2 recurrent + 2
output, the block run 3 times: 10 layer executions) and pin that

* the plan is read from the live config, so it follows the pass count;
* a residual capture or patch at a step acts on that execution and no other;
* the attention tap engages once per execution, reproduces the model, and an
  edit limited to steps of one pass leaves the other passes alone;
* a white-box analyzer that has not been moved to execution steps is refused on
  a looped model, and nothing changes on a plain one.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from evalrx.analyzers._internals.access import decoder_stack  # noqa: E402
from evalrx.analyzers._internals.attn_tap import attention_tap, check_fidelity, knockout  # noqa: E402
from evalrx.analyzers._internals.heads import head_capture, mixer_hooks  # noqa: E402
from evalrx.analyzers._internals.residual import batched_patch, residual_hooks, step_inputs  # noqa: E402
from evalrx.analyzers._internals.sites import StepClock  # noqa: E402
from evalrx.core.analyzer import Analyzer, looped_stack_gap  # noqa: E402
from evalrx.core.capability import Capability, LoopedStackError  # noqa: E402
from evalrx.core.case import CaseBatch, FailureCase, Inputs, Label  # noqa: E402
from evalrx.core.execution import ExecutionPlan, mark_looped  # noqa: E402
from evalrx.core.registry import registry  # noqa: E402
from evalrx.core.result import Result  # noqa: E402
from evalrx.eval_agent.triage.executor import gate  # noqa: E402
from tests.tiny_whitebox import HAS_DORY, TinyVLM, image  # noqa: E402

# -- the plan --------------------------------------------------------------------------------


def test_a_plain_stack_has_one_step_per_layer():
    plan = ExecutionPlan(4)
    assert not plan.looped and plan.n_steps == 4
    assert [(s.layer, s.call, s.loop_pass, s.section) for s in plan.steps] == [
        (i, 0, None, "stack") for i in range(4)]
    assert plan.labels() == ["L0", "L1", "L2", "L3"]
    assert plan.describe() == {"n_layers": 4, "n_steps": 4, "looped": False}


def test_a_looped_block_has_one_step_per_layer_and_pass():
    plan = ExecutionPlan(6, loop_start=2, loop_end=4, passes=3)
    assert plan.looped and plan.n_steps == 10
    assert [s.layer for s in plan.steps] == [0, 1, 2, 3, 2, 3, 2, 3, 4, 5]
    assert [s.loop_pass for s in plan.steps] == [None, None, 1, 1, 2, 2, 3, 3, None, None]
    assert [s.section for s in plan.steps] == ["input"] * 2 + ["loop"] * 6 + ["output"] * 2
    assert plan.labels() == ["L0", "L1", "L2@1", "L3@1", "L2@2", "L3@2", "L2@3", "L3@3", "L4", "L5"]
    assert plan.step_of(3, 0) == 3 and plan.step_of(3, 2) == 7 and plan.step_of(5, 0) == 9
    assert plan.steps_of_layer(2) == [2, 4, 6] and plan.layer_of(6) == 2
    described = plan.describe()
    assert described["n_layers"] == 6 and described["n_steps"] == 10 and described["passes"] == 3
    assert described["steps"][4] == [2, 2]
    # one pass is still a looped stack: the same executions as a plain one, named by section
    once = ExecutionPlan(6, loop_start=2, loop_end=4, passes=1)
    assert once.looped and [s.layer for s in once.steps] == list(range(6))


def test_a_call_the_plan_does_not_have_is_an_error_that_names_the_cause():
    with pytest.raises(RuntimeError, match="ran 2 times in one forward.*LoopSpec"):
        ExecutionPlan(4).step_of(1, 1)
    with pytest.raises(ValueError, match="does not fit"):
        ExecutionPlan(4, loop_start=3, loop_end=6)


# -- a real looped stack ----------------------------------------------------------------------

pytestmark_dory = pytest.mark.skipif(not HAS_DORY, reason="transformers has no Dory class (needs >= 5.24)")


@pytest.fixture(scope="module")
def dory():
    if not HAS_DORY:
        pytest.skip("transformers has no Dory class (needs >= 5.24)")
    return TinyVLM("dory")


PROMPT = Inputs(prompt="what is shown here", image=None)


def _logits(model, inputs=PROMPT):
    return model.forward(inputs, capture={Capability.LOGITS}).require(Capability.LOGITS)[-1].float()


def test_the_plan_follows_the_pass_count_of_the_live_config(dory):
    module = dory._loaded[0]
    stack = decoder_stack(module)
    assert stack.n_layers == 6 and stack.n_steps == 10 and stack.plan.passes == 3
    assert stack.n_softmax == 6 and stack.n_softmax_steps == 10 and stack.side_state == ()
    assert len(stack.step_attn) == 10 and stack.step_attn[2] is stack.step_attn[4] is stack.attn[2]
    with dory.at_loop_passes(1):
        assert decoder_stack(module).n_steps == 6
    with dory.at_loop_passes(4):
        assert decoder_stack(module).n_steps == 12
    trace = dory.forward(PROMPT, capture={Capability.HIDDEN_STATES, Capability.ATTENTION})
    assert trace.extras["execution"]["n_steps"] == 10
    assert len(trace.attentions) == 10 and len(trace.hidden_states) == 11   # the embedding output first


def test_a_capture_at_a_step_reads_that_execution(dory):
    trace = dory.forward(PROMPT, capture={Capability.HIDDEN_STATES})
    hidden = trace.hidden_states                     # [embedding, output of step 0, ..., of step 9]
    with residual_hooks(dory, capture={s: None for s in range(10)}) as res:
        dory.forward(PROMPT, capture={Capability.LOGITS})
    assert sorted(res.captured) == list(range(10))
    # the state entering a step is the previous step's output ...
    for step in (0, 1, 3, 5, 7, 8, 9):
        assert torch.allclose(res.captured[step], hidden[step], atol=1e-6), step
    # ... except where a pass begins: Dory adds its input section's output back in there,
    # outside any layer, and the hook reads what the layer reads
    for step in (2, 4, 6):
        assert not torch.allclose(res.captured[step], hidden[step], atol=1e-4), step
    # the three executions of one module are three states
    assert not torch.allclose(res.captured[3], res.captured[5], atol=1e-4)
    assert not torch.allclose(res.captured[5], res.captured[7], atol=1e-4)


def test_a_patch_at_a_step_acts_on_that_pass_only(dory):
    base = _logits(dory)
    with residual_hooks(dory, capture={5: None, 7: None}) as res:
        dory.forward(PROMPT, capture={Capability.LOGITS})
    last = res.captured[5].shape[0] - 1
    # writing a step's own state back is inert
    with residual_hooks(dory, replace={5: ([last], res.captured[5][[last]])}):
        assert torch.allclose(_logits(dory), base, atol=1e-5)
    # writing pass 3's state of that layer into pass 2 is not
    with residual_hooks(dory, replace={5: ([last], res.captured[7][[last]])}):
        moved = _logits(dory)
    assert not torch.allclose(moved, base, atol=1e-4)
    # and it is another edit than writing pass 2's state into pass 3
    with residual_hooks(dory, replace={7: ([last], res.captured[5][[last]])}):
        other = _logits(dory)
    assert not torch.allclose(other, base, atol=1e-4) and not torch.allclose(other, moved, atol=1e-4)
    # the capture after a replacement at the same step sees the written value
    with residual_hooks(dory, replace={5: ([last], res.captured[7][[last]])}, capture={5: [last]}) as again:
        dory.forward(PROMPT, capture={Capability.LOGITS})
    assert torch.allclose(again.captured[5][0], res.captured[7][last], atol=1e-6)


def test_a_batched_patch_carries_one_step_per_row(dory):
    module = dory._loaded[0]
    ids = torch.tensor([[1, 2, 40, 41, 42, 43]])
    with residual_hooks(dory, capture={3: None, 5: None}) as res:
        plain = module(input_ids=ids).logits[0, -1]
    rows = ids.repeat(3, 1)
    patches = {3: [(0, 5, res.captured[3][5])], 5: [(1, 5, res.captured[3][5])]}
    with batched_patch(dory, patches):
        out = module(input_ids=rows).logits[:, -1]
    assert torch.allclose(out[0], plain, atol=1e-5)            # its own state: inert
    assert not torch.allclose(out[1], plain, atol=1e-4)        # pass 1's state written into pass 2
    assert torch.allclose(out[2], plain, atol=1e-5)            # the row without a patch
    seen = []
    with step_inputs(dory, [4, 9], lambda step, hidden: seen.append((step, tuple(hidden.shape)))):
        module(input_ids=rows)
    assert seen == [(4, (3, 6, 32)), (9, (3, 6, 32))]


def test_steps_outside_the_plan_are_refused(dory):
    with pytest.raises(ValueError, match=r"step 10 outside \[0, 10\)"):
        with residual_hooks(dory, capture={10: None}):
            pass
    with dory.at_loop_passes(1):
        with pytest.raises(ValueError, match=r"step 6 outside \[0, 6\)"):
            with residual_hooks(dory, capture={6: None}):
                pass


def test_the_tap_engages_every_execution_and_reproduces_the_model(dory):
    verdict = check_fidelity(dory, PROMPT)
    assert verdict["tap_layers_expected"] == 10 and verdict["tap_layers_engaged"] == 10
    assert verdict["tap_faithful"] and verdict["tap_argmax_same"]
    with attention_tap(dory) as state:
        dory.forward(PROMPT, capture={Capability.LOGITS})
        dory.forward(PROMPT, capture={Capability.LOGITS})       # the count starts again per forward
    assert state.calls == list(range(10)) * 2


def test_an_edit_limited_to_one_pass_leaves_the_other_passes_alone(dory):
    inputs = Inputs(prompt="what is shown here", image=image(0))
    trace = dory.forward(inputs, capture={Capability.LOGITS})
    media = list(trace.token_type_map.image_pos)
    queries = [trace.seq_len - 1]
    native: dict = {}
    with attention_tap(dory, on_probs=lambda step, probs: native.__setitem__(step, probs.detach().clone())):
        base = _logits(dory, inputs)
    edited: dict = {}
    # steps 4 and 5 are the block's two layers in pass 2
    with attention_tap(dory, [knockout(media, queries=queries, layers=[4, 5])],
                       on_probs=lambda step, probs: edited.__setitem__(step, probs.detach().clone())):
        cut = _logits(dory, inputs)
    assert not torch.allclose(cut, base, atol=1e-5)
    for step in (4, 5):
        assert float(edited[step][0, :, -1, media].abs().max()) == 0.0
    for step in (0, 1, 2, 3):                                   # before the edit: untouched
        assert torch.equal(edited[step], native[step])
    assert float(edited[2][0, :, -1, media].sum()) > 0          # pass 1 of the same module still reads the media
    # the same edit on pass 3 is another intervention
    with attention_tap(dory, [knockout(media, queries=queries, layers=[6, 7])]):
        assert not torch.allclose(_logits(dory, inputs), cut, atol=1e-5)


def test_a_looped_module_without_its_mark_is_caught_at_the_first_forward(dory):
    module = dory._loaded[0]
    loop = module.__dict__["_evalrx_loop"]
    mark_looped(module, None)
    try:
        assert decoder_stack(module).n_steps == 6            # read as a plain stack ...
        with pytest.raises(RuntimeError, match="ran 2 times in one forward"):
            with residual_hooks(dory, capture={2: None}):
                dory.forward(PROMPT, capture={Capability.LOGITS})   # ... until a layer runs twice
    finally:
        mark_looped(module, loop)


def test_on_a_plain_stack_a_step_is_a_layer_whoever_runs_the_forward():
    plan = ExecutionPlan(3)
    owner = torch.nn.Identity()
    clock = StepClock(plan, owner)
    with clock:
        # the owner's forward was never seen: no count is kept, a layer is its own step
        assert [clock.tick(1), clock.tick(1), clock.tick(2)] == [1, 1, 2]
        owner(torch.zeros(1))
        assert clock.tick(1) == 1
        with pytest.raises(RuntimeError, match="ran 2 times"):
            clock.tick(1)
        owner(torch.zeros(1))
        assert clock.tick(1) == 1


# -- the gate ---------------------------------------------------------------------------------


class _ByLayer(Analyzer):
    name = "by_layer_probe"
    requires = frozenset({Capability.HIDDEN_STATES})

    def _run(self, model, cases):
        return Result(analyzer=self.name, model=repr(model), cases=cases, findings={})


class _ByStep(_ByLayer):
    name = "by_step_probe"
    execution_steps = True


class _BlackBox(_ByLayer):
    name = "black_box_probe"
    requires = frozenset({Capability.GENERATE})


def test_a_white_box_analyzer_runs_on_a_looped_model_only_when_it_addresses_steps(dory):
    assert "indexes the decoder by layer module" in looped_stack_gap(_ByLayer, dory)
    assert looped_stack_gap(_ByStep, dory) is None and looped_stack_gap(_BlackBox, dory) is None
    with pytest.raises(LoopedStackError, match="loops over a block of its decoder layers"):
        _ByLayer().run(dory, "q")
    assert _ByStep().run(dory, "q").findings == {} and _BlackBox().run(dory, "q").findings == {}
    cases = CaseBatch([FailureCase(id="c", inputs=PROMPT, expected="x", label=Label.FAIL)])
    assert "indexes the decoder by layer module" in gate(_ByLayer(), dory, cases)
    assert gate(_ByStep(), dory, cases) is None


def test_the_gate_changes_nothing_on_a_plain_model():
    plain = TinyVLM("qwen2_5_vl")
    assert looped_stack_gap(_ByLayer, plain) is None
    assert _ByLayer().run(plain, "q").findings == {}


def test_selection_offers_a_looped_model_only_the_step_addressed_white_box_analyzers(dory):
    names = set(registry.analyzers.names_compatible_with(dory))
    assert {"patchscope", "embed_lens", "attention_knockout", "attention_sensitivity", "attention_temperature",
            "gradcam", "generic_attention", "loop_contrast", "causal_trace", "attribution_patching",
            "path_patching", "attention", "attention_rollout", "attention_sink", "relative_attention", "cka",
            "linear_probe", "token_entropy", "weight_edit_audit"} <= names
    plain = set(registry.analyzers.names_compatible_with(TinyVLM("qwen2_5_vl")))
    held_back = {n for n in plain - names
                 if not getattr(registry.analyzers.get(n), "execution_steps", False)}
    # what stays closed: the head decomposition (its premise fails on a looped stack) and two stubs
    assert held_back == {"head_attribution", "opera", "vcd"}
    assert "loop_contrast" not in plain


TAPPING = ("attention_knockout", "attention_sensitivity", "attention_temperature", "generic_attention")


def test_the_gate_says_beforehand_that_the_attention_tap_cannot_act():
    """The reason is the analyzer's own refusal, so the action is typed unsupported (no model
    call, the battery counts it as covered) and not failed."""
    from evalrx.core.spec import AttnSemantics
    from evalrx.eval_agent.triage.actions import UNSUPPORTED, ProbeAction
    from evalrx.eval_agent.triage.executor import execute

    cases = _batch()
    unverified = TinyVLM("qwen2_5_vl", attn_semantics=AttnSemantics.UNVERIFIED)
    plain = TinyVLM("qwen2_5_vl")
    for name in TAPPING:
        analyzer = registry.analyzers.get(name)()
        assert analyzer.taps_attention
        why = gate(analyzer, unverified, cases)
        assert why and "attn_semantics='unverified'" in why and why.startswith(name)
        with pytest.raises(ValueError) as refusal:
            analyzer.run(unverified, cases)
        assert str(refusal.value) == why
        assert gate(analyzer, plain, cases) is None
    # an analyzer that only reads the residual stream is not held back by the attention
    assert gate(registry.analyzers.get("gradcam")(), unverified, cases) is None
    # the flag is set on exactly the analyzers that make this check themselves
    import inspect
    import sys

    registered = registry.analyzers.all()
    assert {n for n, cls in registered.items() if cls.taps_attention} == set(TAPPING)
    assert {n for n, cls in registered.items()
            if "check_editable_attention(" in inspect.getsource(sys.modules[cls.__module__])} == set(TAPPING)

    action = ProbeAction(analyzer="attention_knockout", config={}, case_ids=tuple(c.id for c in cases),
                         route="N", purpose="t")
    seen = execute(action, "a", 1, registry.analyzers.get("attention_knockout")(), unverified, cases,
                   fidelity_check="edit")
    assert seen.status == UNSUPPORTED and "attn_semantics='unverified'" in seen.error
    assert seen.cost["calls"] == {}


# -- the moved analyzers ----------------------------------------------------------------------


def _batch(n: int = 3) -> CaseBatch:
    return CaseBatch([FailureCase(id=f"c{i}", inputs=Inputs(prompt=f"what is shown here {i}", image=image(i)),
                                  expected="x", label=Label.FAIL if i % 2 else Label.PASS) for i in range(n)])


def test_attention_knockout_bands_are_thirds_of_the_executions(dory):
    findings = registry.analyzers.get("attention_knockout")(target="prediction").run(dory, _batch()).findings
    assert findings["n_layers"] == 10 and findings["execution"]["n_layers"] == 6
    assert findings["layer_bands"] == {"early": [0, 3], "mid": [3, 7], "late": [7, 10]}
    fidelity = findings["tap_fidelity"]
    assert fidelity["faithful"] and fidelity["tap_layers_expected"] == 10 and fidelity["tap_layers_engaged"] == 10
    assert findings["n_cases_analyzed"] == 3


def test_patchscope_reads_the_answer_at_execution_steps(dory):
    findings = registry.analyzers.get("patchscope")(target="prediction", n_points=10, media_layers=0).run(
        dory, _batch()).findings
    assert findings["n_layers"] == 10 and findings["layers_read"] == list(range(10))
    assert findings["patch_fidelity"]["faithful"] and findings["execution"]["passes"] == 3
    assert findings["n_cases_analyzed"] == 3
    with dory.at_loop_passes(1):
        once = registry.analyzers.get("patchscope")(target="prediction", n_points=10, media_layers=0).run(
            dory, _batch()).findings
    assert once["n_layers"] == 6 and once["layers_read"] == list(range(6))


def test_embed_lens_reads_the_media_tokens_at_a_step(dory):
    late = registry.analyzers.get("embed_lens")(layer=0.9).run(dory, _batch()).findings
    assert late["n_layers"] == 10 and late["layer_used"] == 8 and late["execution"]["n_steps"] == 10
    assert late["n_cases_analyzed"] == 3


def test_the_attention_scaling_analyzers_edit_bands_of_executions(dory):
    sens = registry.analyzers.get("attention_sensitivity")(target="prediction", band="mid").run(
        dory, _batch()).findings
    assert sens["n_layers"] == 10 and sens["execution"]["passes"] == 3 and sens["tap_fidelity"]["faithful"]
    temp = registry.analyzers.get("attention_temperature")(target="prediction", band="late").run(
        dory, _batch()).findings
    assert temp["n_layers"] == 10 and temp["tt_edited_layers"] == 3      # steps 7, 8, 9
    everywhere = registry.analyzers.get("attention_temperature")(target="prediction").run(dory, _batch()).findings
    assert everywhere["tt_edited_layers"] == 10


def test_the_relevance_maps_read_executions(dory):
    cam = registry.analyzers.get("gradcam")(target="prediction", layer=0.5).run(dory, _batch()).findings
    assert cam["n_layers"] == 10 and cam["layer_used"] == 4 and cam["execution"]["steps"][4] == [2, 2]
    assert "_side_state" not in cam and cam["n_cases_analyzed"] == 3
    rel = registry.analyzers.get("generic_attention")(target="prediction").run(dory, _batch()).findings
    assert rel["n_layers"] == 10 and rel["tap_fidelity"]["tap_layers_engaged"] == 10
    assert rel["n_cases_analyzed"] == 3 and rel["mean_media_share"] is not None


def test_the_lens_analyzers_read_one_state_per_execution(dory):
    lens = registry.analyzers.get("logit_lens")().run(dory, _batch()).findings
    assert lens["n_layers"] == 11 and lens["execution"]["n_steps"] == 10      # the embedding, then 10 executions
    assert all(0 <= row["decision_layer"] <= 10 for row in lens["per_case"])
    contrast = registry.analyzers.get("layer_contrast")().run(dory, _batch()).findings
    assert contrast["n_layers"] == 11 and contrast["execution"]["passes"] == 3
    tuned = registry.analyzers.get("tuned_lens")(steps=5, train_tokens=64).run(dory, _batch()).findings
    assert tuned["n_layers"] == 10 and len(tuned["fit_kl_per_layer"]) == 10
    with dory.at_loop_passes(1):
        assert registry.analyzers.get("logit_lens")().run(dory, _batch()).findings["n_layers"] == 7


def test_the_unembedding_carries_a_per_token_logit_scale(dory):
    module = dory._loaded[0]
    head = module.lm_head
    before = head.logit_scale.data.clone()
    try:
        with torch.no_grad():
            head.logit_scale.mul_(torch.linspace(0.5, 1.5, head.logit_scale.shape[0]))
        ids = torch.tensor([[1, 2, 40, 41, 42, 43]])
        out = module(input_ids=ids, output_hidden_states=True)
        readout = out.hidden_states[-1][0].float() @ dory.unembed_weight().T    # the last entry is post-norm
        assert torch.allclose(readout, out.logits[0].float(), atol=1e-4)
        bare = out.hidden_states[-1][0].float() @ head.weight.float().T
        assert not torch.allclose(bare, out.logits[0].float(), atol=1e-2)
    finally:
        head.logit_scale.data.copy_(before)


# -- the second batch: trace readers, media patching, head outputs, weight edits ---------------


def _labelled(n: int = 8) -> CaseBatch:
    return CaseBatch([FailureCase(id=f"c{i}", inputs=Inputs(prompt=f"what is shown here {i}", image=image(i)),
                                  expected="x", label=Label.FAIL if i % 2 else Label.PASS) for i in range(n)])


def test_the_trace_readers_count_executions(dory):
    get = registry.analyzers.get
    attention = get("attention")(layer=7).run(dory, _batch()).findings
    assert attention["num_layers"] == 10 and attention["execution"]["passes"] == 3
    assert all("media_mass_mid" in row for row in attention["per_case"])
    rollout = get("attention_rollout")().run(dory, _batch(1)).findings
    assert rollout["n_layers"] == 10 and "starts again" in rollout["_loop_note"]
    sink = get("attention_sink")().run(dory, _batch()).findings
    assert sink["n_layers"] == 10 and len(sink["per_layer_sink"]) == 10 and sink["execution"]["n_steps"] == 10
    relative = get("relative_attention")(layer=0.5).run(dory, _batch()).findings
    assert relative["n_layers"] == 10 and relative["layer_used"] == 4 and relative["execution"]["steps"][4] == [2, 2]
    cka = get("cka")().run(dory, _batch(1)).findings
    assert cka["n_layers"] == 11 and len(cka["adjacent_layer_cka"]) == 10      # the embedding, then 10 executions
    probe = get("linear_probe")(epochs=5).run(dory, _labelled()).findings
    assert probe["n_layers"] == 11 and len(probe["per_layer_accuracy"]) == 11 and probe["execution"]["passes"] == 3
    entropy = get("token_entropy")().run(dory, _batch(1)).findings
    assert entropy["seq_len"] > 0
    with dory.at_loop_passes(1):
        assert get("attention_sink")().run(dory, _batch()).findings["n_layers"] == 6


def test_the_trace_readers_report_no_plan_on_a_plain_stack():
    plain = TinyVLM("qwen2_5_vl")
    sink = registry.analyzers.get("attention_sink")().run(plain, _batch()).findings
    assert "execution" not in sink
    assert "_loop_note" not in registry.analyzers.get("attention_rollout")().run(plain, _batch(1)).findings


def test_causal_trace_restores_at_execution_steps(dory):
    findings = registry.analyzers.get("causal_trace")(n_points=10, min_effect=0.0, target="prediction").run(
        dory, _batch()).findings
    assert findings["n_layers"] == 10 and findings["layers_probed"] == list(range(10))
    # passes 1 and 2 of the block: a later pass starts again from the corrupted input section
    assert findings["partial_restore_layers"] == [2, 3, 4, 5] and findings["execution"]["passes"] == 3
    assert "starts again from the state before the loop" in findings["_caveat"]
    traced = [row for row in findings["per_case"] if "ct_media_handoff_frac" in row]
    assert traced and findings["n_traced"] == len(traced)
    partial_depths = {round(step / 9, 4) for step in (2, 3, 4, 5)}
    assert all(row["ct_media_handoff_frac"] not in partial_depths for row in traced)


def test_a_media_restore_before_the_last_pass_is_partial_and_complete_from_it_on(dory):
    """The reason the hand-off skips the earlier passes, measured: with the media corrupted,
    writing the clean media states back at the last pass's first step gives the clean logits at
    the media positions' readers only if nothing downstream re-adds the corrupted state."""
    stack = decoder_stack(dory._loaded[0])
    inputs = _batch(1)[0].inputs
    trace = dory.forward(inputs, capture={Capability.LOGITS})
    media = trace.token_type_map.image_pos
    with residual_hooks(dory, capture={s: None for s in range(stack.n_steps)}) as clean:
        base = dory.forward(inputs, capture={Capability.LOGITS}).logits[-1]
    noise = torch.randn(len(media), clean.captured[0].shape[-1], generator=torch.Generator().manual_seed(0))
    corrupt = {0: (media, clean.captured[0][media] + 3 * noise)}

    def restored_at(step: int):
        plan = dict(corrupt) if step else {}
        plan[step] = (list(range(trace.seq_len)), clean.captured[step])   # every position: the whole state
        with residual_hooks(dory, replace=plan):
            return dory.forward(inputs, capture={Capability.LOGITS}).logits[-1]

    first_of_last_pass, first_of_pass_one = 6, 2
    assert torch.allclose(restored_at(first_of_last_pass), base, atol=1e-5)
    assert not torch.allclose(restored_at(first_of_pass_one), base, atol=1e-3)


def test_attribution_patching_estimates_and_checks_at_execution_steps(dory):
    findings = registry.analyzers.get("attribution_patching")(min_effect=0.0, n_verify=2, target="prediction").run(
        dory, _batch()).findings
    assert findings["n_layers"] == 10 and findings["execution"]["n_steps"] == 10
    assert findings["verify_layers"] and all(0 < layer < 9 for layer in findings["verify_layers"])
    assert findings["n_traced"] >= 1


def test_mixer_outputs_are_read_and_written_by_execution_step(dory):
    stack = decoder_stack(dory._loaded[0])
    with mixer_hooks(dory, capture=True) as clean:
        base = _logits(dory)
    assert sorted(clean.inputs) == list(range(10))
    # layer 2 runs at steps 2, 4, 6 and writes something else each time
    assert not torch.allclose(clean.inputs[2], clean.inputs[4]) and not torch.allclose(clean.inputs[4], clean.inputs[6])
    with mixer_hooks(dory, replace=dict(clean.inputs)):
        assert torch.allclose(_logits(dory), base, atol=1e-5)          # every step frozen at its own output
    zero = torch.zeros_like(clean.inputs[4])
    with mixer_hooks(dory, capture=True, replace={4: zero}) as edited:
        moved = _logits(dory)
    assert not torch.allclose(moved, base, atol=1e-4)
    assert torch.equal(edited.inputs[4], zero) and torch.allclose(edited.inputs[2], clean.inputs[2])
    assert not torch.allclose(edited.inputs[6], clean.inputs[6])        # the later pass saw the edit
    with pytest.raises(ValueError, match="outside"):
        with mixer_hooks(dory, replace={stack.n_steps: zero}):
            pass


def test_path_patching_names_a_sender_by_its_execution(dory):
    findings = registry.analyzers.get("path_patching")(top_k=0, min_effect=0.0, target="prediction").run(
        dory, _batch()).findings
    assert findings["n_layers"] == 10 and len(findings["heads_per_layer"]) == 10
    assert findings["execution"]["passes"] == 3 and findings["n_traced"] >= 1
    labels = decoder_stack(dory._loaded[0]).plan.labels()
    table = registry.analyzers.get("path_patching")(top_k=0, min_effect=0.0, target="prediction").run(
        dory, _batch(1)).artifacts["head_tables"]["c0"]
    assert len(table) == sum(findings["heads_per_layer"])
    assert {row["head"].split(".")[0] for row in table} == set(labels)
    assert any(row["head"].startswith("L2@2.") and row["layer"] == 4 for row in table)


def test_path_patching_keeps_its_head_names_on_a_plain_stack():
    plain = TinyVLM("qwen2_5_vl")
    result = registry.analyzers.get("path_patching")(top_k=2, min_effect=0.0, target="prediction").run(
        plain, _batch(1))
    assert "execution" not in result.findings
    assert all(row["head"] == f"L{row['layer']}.H{row['head_index']}" for row in result.artifacts["head_tables"]["c0"])


def test_the_head_decomposition_stays_closed_on_a_looped_stack_and_says_why(dory):
    analyzer = registry.analyzers.get("head_attribution")
    assert "sum of those writes" in looped_stack_gap(analyzer, dory)
    with pytest.raises(LoopedStackError, match="sum of those writes"):
        analyzer().run(dory, _batch())
    assert "sum of those writes" in gate(analyzer(), dory, _batch())
    with pytest.raises(ValueError, match="carries state around the block"):
        with head_capture(dory):
            pass
    assert looped_stack_gap(analyzer, TinyVLM("qwen2_5_vl")) is None
    # the two unwritten analyzers stay closed too, and do not claim to index layers
    assert all("stub" in looped_stack_gap(registry.analyzers.get(name), dory) for name in ("opera", "vcd"))


def test_the_steering_control_of_a_weight_audit_shifts_by_the_mean_effect_per_use(dory, monkeypatch):
    """An edited weight of the looped block is used once per pass. The constant shift that
    stands in for the edit is added at every use, so it is the edit's mean effect per use."""
    import numpy as np

    import evalrx.wsp.direction as direction
    from evalrx.analyzers.weights import WeightEditAudit
    from evalrx.wsp import TensorEdit, WeightEdit

    module = dory._loaded[0]
    name = "model.layers.2.mlp.down_proj.weight"                         # layer 2 is in the looped block
    weight = dict(module.named_parameters())[name]
    delta = np.random.default_rng(0).normal(size=tuple(weight.shape)).astype("float32") * 1e-3
    edit = WeightEdit([TensorEdit(name=name, delta=delta)])
    cases = CaseBatch([FailureCase(id=f"t{i}", inputs=Inputs(prompt=f"plain text {i}"), expected="x",
                                   label=Label.FAIL) for i in range(3)])

    seen: list = []
    owner = module.model.layers[2].mlp.down_proj
    handle = owner.register_forward_pre_hook(lambda _m, args: seen.append(args[0].detach()[0, -1].double()))
    try:
        for case in cases:
            dory.forward(case.inputs, capture={Capability.LOGITS})
    finally:
        handle.remove()
    assert len(seen) == 9                                                # 3 cases, 3 passes each
    expected = torch.from_numpy(delta).double() @ torch.stack(seen).mean(0)

    captured: dict = {}
    real = direction.output_shift

    def spy(model, shifts):
        captured.update(shifts)
        return real(model, shifts)

    monkeypatch.setattr(direction, "output_shift", spy)
    findings = WeightEditAudit(edit=edit, controls=(), steering=True).run(dory, cases).findings
    assert findings["n_cases_analyzed"] == 3
    assert torch.allclose(captured[name], expected, atol=1e-9)


def test_the_continuation_audit_steers_by_the_mean_effect_per_use_too(dory, monkeypatch):
    import numpy as np

    import evalrx.wsp.direction as direction
    from evalrx.analyzers.weights import WeightEditContinuationAudit
    from evalrx.wsp import TensorEdit, WeightEdit
    from evalrx.wsp.continuation import encode_continuations

    module = dory._loaded[0]
    name = "model.layers.2.mlp.down_proj.weight"
    weight = dict(module.named_parameters())[name]
    delta = np.random.default_rng(0).normal(size=tuple(weight.shape)).astype("float32") * 1e-3
    edit = WeightEdit([TensorEdit(name=name, delta=delta)])
    cases = CaseBatch([FailureCase(id=f"t{i}", inputs=Inputs(prompt=f"ab {i}"), observed="abcabcabcabc xyz" * 2,
                                   label=Label.FAIL) for i in range(2)])

    sequences, _ = encode_continuations(dory, cases, groups="none", repeat_ngram=2, max_tokens=4096)
    seen: list = []
    current: dict = {}
    owner = module.model.layers[2].mlp.down_proj
    handle = owner.register_forward_pre_hook(
        lambda _m, args: seen.append(args[0].detach()[0].double()[current["positions"]]))
    try:
        for sequence in sequences:
            current["positions"] = torch.tensor([i - 1 for i in sequence.targets])
            with torch.no_grad():
                module(input_ids=torch.tensor([sequence.ids]))
    finally:
        handle.remove()
    assert len(seen) == 3 * len(sequences)                               # once per pass
    n_scored = sum(len(sequence.targets) for sequence in sequences)
    expected = torch.from_numpy(delta).double() @ (torch.cat(seen).sum(0) / (n_scored * 3))

    captured: dict = {}
    real = direction.output_shift

    def spy(model, shifts):
        captured.update(shifts)
        return real(model, shifts)

    monkeypatch.setattr(direction, "output_shift", spy)
    findings = WeightEditContinuationAudit(edit=edit, controls=(), steering=True, groups="none").run(
        dory, cases).findings
    assert findings["n_cases_analyzed"] == 2
    assert torch.allclose(captured[name], expected, atol=1e-8)
