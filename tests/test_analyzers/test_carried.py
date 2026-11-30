"""Residual writes on a stack whose layers read block states and messages (Inkling 2).

Such a layer reads more than the hidden state it is called with, and the model's own
loop keeps the block states in a local variable. The tests use two real Inkling 2 loop
stacks at toy size (``tests/tiny_whitebox.py``: one and two block boundaries per pass)
and pin, against the model itself, that

* the site state at a step has the parts the layer execution reads;
* writing a run's own state back changes nothing, at every step;
* a write at the embedding output is the model run on those embeddings;
* every position in another run's state makes the rest of the forward that run's;
* what a pass reads its messages from is part of the state: the state entering the
  last pass of a run at another pass count turns the run into that run;
* the gradient with respect to a site state is the effect of writing to it;
* the residual analyzers run on such a stack, and a layout the hooks do not know is
  still refused, beforehand by the triage gate.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from evalrx.analyzers._internals.access import decoder_stack  # noqa: E402
from evalrx.analyzers._internals.carried import SiteLayout, carried_state  # noqa: E402
from evalrx.analyzers._internals.residual import batched_patch, residual_hooks  # noqa: E402
from evalrx.core.capability import Capability  # noqa: E402
from evalrx.core.case import CaseBatch, FailureCase, Inputs, Label  # noqa: E402
from evalrx.core.model import CaptureSpec  # noqa: E402
from evalrx.core.registry import registry  # noqa: E402
from evalrx.eval_agent.triage.executor import gate  # noqa: E402
from tests.tiny_whitebox import HAS_DORY, HAS_INKLING_LOOP, INKLING_DEEP, TinyVLM, image  # noqa: E402

pytestmark = pytest.mark.skipif(not HAS_INKLING_LOOP, reason="transformers has no Inkling 2 loop class (needs >= 5.24)")

A = Inputs(prompt="what is shown here 1", image=image(1))
B = Inputs(prompt="tell me the colour 2", image=image(2))     # as many tokens as A
DIM = 32


@pytest.fixture(scope="module", params=["inkling2_loop", INKLING_DEEP])
def inkling(request):
    return TinyVLM(request.param)


@pytest.fixture(scope="module")
def deep():
    return TinyVLM(INKLING_DEEP)


def _batch(n: int = 4) -> CaseBatch:
    return CaseBatch([FailureCase(id=f"c{i}", inputs=Inputs(prompt=f"what is shown here {i}", image=image(i)),
                                  expected="x", label=Label.FAIL if i % 2 else Label.PASS) for i in range(n)])


def _logits(model, inputs, **hooks):
    with torch.no_grad(), residual_hooks(model, **hooks) as session:
        trace = model.forward(inputs, capture={Capability.LOGITS})
    return trace.require(Capability.LOGITS).double(), session.captured


def _states(model, inputs):
    """Every step's site state ``(seq, width)`` and the run's logits."""
    n_steps = decoder_stack(model._hf[0]).n_steps
    logits, states = _logits(model, inputs, capture=dict.fromkeys(range(n_steps)), carried=True)
    return logits, states


# -- the layout --------------------------------------------------------------------------------


def test_the_site_state_has_the_parts_a_layer_execution_reads():
    """Block boundaries at layers 0, 2, 4(, 6): the state entering a boundary layer becomes a
    block state. From the second pass on a looped layer also reads the previous pass: the
    block states that pass appended after its first, and its last hidden state."""
    carry, gap = carried_state(decoder_stack(TinyVLM("inkling2_loop")._hf[0]))
    assert gap is None and (carry.n_pre, carry.n_loop) == (1, 1)
    #                       L0 L1 L2@1 L3@1 L2@2 L3@2 L2@3 L3@3 L4 L5
    assert carry.n_blocks == [0, 1, 1, 2, 1, 2, 1, 2, 2, 3]
    assert carry.n_memory == [0, 0, 0, 0, 1, 1, 1, 1, 0, 0]
    carry, gap = carried_state(decoder_stack(TinyVLM(INKLING_DEEP)._hf[0]))
    assert gap is None and (carry.n_pre, carry.n_loop) == (1, 2)
    assert carry.n_blocks == [0, 1] + [1, 2, 2, 3] * 3 + [3, 4]
    assert carry.n_memory == [0, 0] + [0] * 4 + [2] * 8 + [0, 0]
    layout = carry.layout(6, DIM)
    assert layout == SiteLayout(DIM, n_blocks=1, n_memory=2)
    assert layout.stream_width == 2 * DIM and layout.width == 4 * DIM


def test_a_stack_without_side_state_has_no_carry():
    assert carried_state(decoder_stack(TinyVLM("qwen2_5_vl")._hf[0])) == (None, None)
    if HAS_DORY:
        assert carried_state(decoder_stack(TinyVLM("dory")._hf[0])) == (None, None)


def test_a_carried_capture_holds_the_hidden_state_first(inkling):
    stack = decoder_stack(inkling._hf[0])
    carry, _ = carried_state(stack)
    _, states = _states(inkling, A)
    _, hidden = _logits(inkling, A, capture=dict.fromkeys(range(stack.n_steps)))
    for step in range(stack.n_steps):
        assert hidden[step].shape[-1] == DIM
        assert states[step].shape[-1] == carry.layout(step, DIM).width
        assert torch.equal(states[step][:, :DIM], hidden[step])
    # the block states entering a step are the hidden states that entered the boundary layers before it
    first_loop = stack.plan.step_of(stack.plan.loop_start, 0)
    assert torch.equal(states[first_loop + 1][:, DIM:2 * DIM], hidden[0])            # entered layer 0
    assert torch.equal(states[first_loop + 1][:, 2 * DIM:3 * DIM], hidden[first_loop])  # entered the first looped layer


def test_on_a_plain_stack_the_site_state_is_the_hidden_state():
    plain = TinyVLM("qwen2_5_vl")
    _, hidden = _logits(plain, A, capture={2: None})
    _, state = _logits(plain, A, capture={2: None}, carried=True)
    assert torch.equal(hidden[2], state[2])


# -- writes ------------------------------------------------------------------------------------


def test_writing_a_runs_own_state_back_changes_nothing(inkling):
    logits, states = _states(inkling, A)
    everywhere = list(range(logits.shape[0]))
    for step, state in states.items():
        again, _ = _logits(inkling, A, replace={step: (everywhere, state)})
        assert torch.equal(again, logits), step
        some, _ = _logits(inkling, A, replace={step: ([3, 7], state[[3, 7]])})
        assert torch.equal(some, logits), step


def test_a_write_at_the_embedding_output_is_the_model_run_on_those_embeddings(inkling):
    """Layer 0 is a block boundary: its input is kept as a block state for every later layer.
    A write that reached layer 0's arguments only would leave that block state clean."""
    module = inkling._hf[0]
    logits, states = _states(inkling, A)
    positions = [3, 4, 5]
    generator = torch.Generator().manual_seed(0)
    embeddings = states[0].clone()
    embeddings[positions] += torch.randn(len(positions), DIM, generator=generator)
    written, _ = _logits(inkling, A, replace={0: (positions, embeddings[positions])})
    with torch.no_grad():
        truth = module(inputs_embeds=embeddings[None]).logits[0].double()
    assert torch.equal(written, truth)
    assert float((truth - logits).abs().max()) > 0.1


def test_every_position_in_another_runs_state_makes_the_rest_of_the_forward_that_run(inkling):
    """Nothing the rest of the forward reads is left out: before the loop, in the last pass and
    after the loop the output is the donor's. In an earlier pass it is not, because each later
    pass starts again from the receiving run's state before the loop."""
    plan = decoder_stack(inkling._hf[0]).plan
    logits_a, states = _states(inkling, A)
    logits_b, _ = _logits(inkling, B)
    assert logits_a.shape == logits_b.shape and float((logits_a - logits_b).abs().max()) > 0.1
    everywhere = list(range(logits_a.shape[0]))
    for step in plan.steps:
        out, _ = _logits(inkling, B, replace={step.index: (everywhere, states[step.index])})
        if step.loop_pass is not None and step.loop_pass < plan.passes:
            assert float((out - logits_a).abs().max()) > 0.1, step.label
            assert float((out - logits_b).abs().max()) > 0.1, step.label
        else:
            assert torch.equal(out, logits_a), step.label


def test_the_state_of_the_last_pass_at_another_pass_count_turns_the_run_into_that_run(inkling):
    """The memory is checked against the model: a run at ``k`` passes is the run's own pass
    ``k`` (``pass_lens``), so the last pass started from the state entering pass ``k`` of a
    ``k``-pass run must compute what that run computed."""
    module = inkling._hf[0]
    plan = decoder_stack(module).plan
    logits, _ = _logits(inkling, A)
    everywhere = list(range(logits.shape[0]))
    entry = plan.step_of(plan.loop_start, plan.passes - 1)
    for other in (2, 4, 5):
        with inkling.at_loop_passes(other):
            source = decoder_stack(module).plan.step_of(plan.loop_start, other - 1)
            donor_logits, donor = _logits(inkling, A, capture={source: None}, carried=True)
        assert float((donor_logits - logits).abs().max()) > 0.1
        out, _ = _logits(inkling, A, replace={entry: (everywhere, donor[source])})
        assert torch.equal(out, donor_logits), other


def test_a_stream_wide_write_leaves_the_memory_alone(inkling):
    """Every pass of this architecture starts from the same hidden and block states, so the
    stream entering pass 3 written with the stream entering pass 1 is a write of itself."""
    plan = decoder_stack(inkling._hf[0]).plan
    carry, _ = carried_state(decoder_stack(inkling._hf[0]))
    logits, states = _states(inkling, A)
    everywhere = list(range(logits.shape[0]))
    first, last = plan.step_of(plan.loop_start, 0), plan.step_of(plan.loop_start, plan.passes - 1)
    stream = carry.layout(last, DIM).stream_width
    assert states[first].shape[-1] == stream < states[last].shape[-1]
    out, _ = _logits(inkling, A, replace={last: (everywhere, states[first])})
    assert torch.equal(out, logits)


def test_a_write_narrower_than_the_site_state_is_refused(inkling):
    _, states = _states(inkling, A)
    with pytest.raises(ValueError, match="a write carries the whole site state"):
        _logits(inkling, A, replace={3: ([0], states[3][[0], :DIM])})
    with pytest.raises(ValueError, match="outside"):
        _logits(inkling, A, replace={99: ([0], states[3][[0]])})


def test_a_batched_patch_writes_one_site_state_per_row(deep):
    """What ``patchscope`` does: each row of one forward gets another step's state.

    A row is compared with the same patch made in a forward of its own. A batch of five
    and a batch of one round differently in float32 (about 1e-5 on these logits, with or
    without a patch), so the comparison allows 1e-3; the patches move the logits by more
    than 1, and by more than 1 from one another."""
    module = deep._hf[0]
    plan = decoder_stack(module).plan
    _, states = _states(deep, A)
    ids = torch.tensor([[1, 2, 40, 41, 42, 43, 44]])
    position = ids.shape[1] - 1
    steps = [0, 3, plan.step_of(plan.loop_start + 1, 1), plan.step_of(plan.loop_start, 2), plan.n_steps - 1]
    singles = []
    for step in steps:
        with torch.no_grad(), residual_hooks(deep, replace={step: ([position], states[step][[10]])}):
            singles.append(module(input_ids=ids).logits[0])
    patches = {step: [(row, position, states[step][10])] for row, step in enumerate(steps)}
    with torch.no_grad(), batched_patch(deep, patches):
        rows = module(input_ids=ids.repeat(len(steps), 1)).logits
    with torch.no_grad():
        plain = module(input_ids=ids).logits[0]

    def gap(a, b) -> float:
        return float((a - b).abs().max())

    for row, single in enumerate(singles):
        assert gap(rows[row], single) < 1e-3, steps[row]
        assert gap(single, plain) > 1.0, steps[row]
        assert all(gap(rows[row], other) > 1.0 for i, other in enumerate(singles) if i != row), steps[row]


# -- gradients ---------------------------------------------------------------------------------


def test_the_gradient_of_a_site_state_is_the_effect_of_writing_to_it(deep):
    """``attribution_patching`` multiplies this gradient by a difference of site states. The
    gradient has to count every later reader of the state: the layer, the block states kept
    for later layers, the messages of the rest of the pass."""
    n_steps = decoder_stack(deep._hf[0]).n_steps
    logits, _ = _logits(deep, A)
    with residual_hooks(deep, capture=dict.fromkeys(range(n_steps)), keep_grad=True, carried=True) as session:
        trace = deep.forward(A, capture={Capability.LOGITS}, spec=CaptureSpec(with_grad=True, to_cpu=False))
    assert torch.equal(trace.logits.detach().double(), logits)      # recording changes nothing
    target = trace.logits[-1, 5] - trace.logits[-1, 9]
    states = [session.captured[step] for step in range(n_steps)]
    grads = torch.autograd.grad(target, states)
    everywhere = list(range(logits.shape[0]))
    generator = torch.Generator().manual_seed(0)
    for step in range(n_steps):
        state = states[step][0].detach()
        direction = torch.zeros_like(state)
        direction[[5, state.shape[0] - 1]] = torch.randn(2, state.shape[-1], generator=generator)
        slope = float((grads[step][0].double() * direction.double()).sum())
        measured = []
        for eps in (1e-3, 3e-4):     # the routers choose experts by top-k: a larger step can cross a switch
            up, _ = _logits(deep, A, replace={step: (everywhere, state + eps * direction)})
            down, _ = _logits(deep, A, replace={step: (everywhere, state - eps * direction)})
            measured.append(float(((up[-1, 5] - up[-1, 9]) - (down[-1, 5] - down[-1, 9])) / (2 * eps)))
        assert min(abs(slope - m) for m in measured) <= 0.03 * max(abs(slope), 0.05), (step, slope, measured)


# -- the analyzers and the gate ----------------------------------------------------------------


def test_patchscope_carries_the_whole_site_state(inkling):
    findings = registry.analyzers.get("patchscope")(media_layers=2).run(inkling, _batch()).findings
    assert findings["patch_fidelity"]["faithful"] and findings["patch_fidelity"]["max_diff"] == 0.0
    assert findings["n_cases_analyzed"] == 4 and findings["execution"]["looped"]
    assert all(len(curve) == findings["n_layers"] for curve in findings["mean_p_target_curves"].values())


def test_causal_trace_restores_whole_site_states(inkling):
    findings = registry.analyzers.get("causal_trace")(min_effect=0.01, n_points=0).run(inkling, _batch()).findings
    plan = decoder_stack(inkling._hf[0]).plan
    assert findings["n_traced"] == 4
    assert findings["partial_restore_layers"] == [s.index for s in plan.steps
                                                 if s.loop_pass is not None and s.loop_pass < plan.passes]
    for label in ("fail", "pass"):
        # restoring the media tokens' embeddings undoes the corruption, block state included
        assert findings["mean_recovery_curves"][f"{label}_media"][0] == pytest.approx(1.0, abs=1e-4)
        # the answer position's embedding was never corrupted: restoring it recovers nothing
        assert findings["mean_recovery_curves"][f"{label}_last"][0] == pytest.approx(0.0, abs=1e-4)


def test_attribution_patching_reads_and_checks_whole_site_states(inkling):
    findings = registry.analyzers.get("attribution_patching")(min_effect=0.01).run(inkling, _batch()).findings
    assert findings["n_traced"] == 4 and findings["verification"]["all"]["n_sites"] >= 8
    assert findings["n_layers"] == decoder_stack(inkling._hf[0]).n_steps


def test_the_gate_lets_residual_writes_through_on_a_layout_it_can_carry(inkling):
    cases = _batch()
    for name in ("patchscope", "causal_trace", "attribution_patching", "pass_patching"):
        assert gate(registry.analyzers.get(name)(), inkling, cases) is None, name
    # path patching splits the mixers' outputs into heads, which it cannot on this attention
    path = registry.analyzers.get("path_patching")()
    why = gate(path, inkling, cases)
    assert why and "no recognised token mixer with an output projection" in why
    with pytest.raises(ValueError) as refusal:
        path.run(inkling, cases)
    assert why in str(refusal.value)
    assert gate(path, TinyVLM("qwen2_5_vl"), cases) is None
    registered = registry.analyzers.all()
    assert {n for n, cls in registered.items() if cls.splits_heads} == {"path_patching", "head_attribution"}


def test_a_side_state_layout_the_hooks_do_not_know_is_refused():
    model = TinyVLM("inkling2_loop")
    layer = model._hf[0].model.layers[3]
    object.__setattr__(layer, "is_block_boundary", "sometimes")      # not the layout carried.py reads
    carry, gap = carried_state(decoder_stack(model._hf[0]))
    assert carry is None and "do not know how to carry" in gap
    _, hidden = _logits(model, A, capture={3: None})                 # captures of the hidden state still work
    assert hidden[3].shape[-1] == DIM
    with pytest.raises(ValueError, match="do not know how to carry"):
        _logits(model, A, replace={3: ([0], hidden[3][[0]])})
    with pytest.raises(ValueError, match="do not know how to carry"):
        _logits(model, A, capture={3: None}, carried=True)
    why = gate(registry.analyzers.get("patchscope")(), model, _batch())
    assert why and "do not know how to carry" in why
    assert gate(registry.analyzers.get("gradcam")(), model, _batch()) is None


def test_a_stack_that_carries_its_block_states_differently_is_caught_at_the_forward():
    """The count of block states at each step is what the carry assumes; a model that hands a
    layer another number raises instead of being written to at the wrong place."""
    model = TinyVLM("inkling2_loop")
    stack = decoder_stack(model._hf[0])
    carry, _ = carried_state(stack)
    carry.n_blocks[3] += 1
    session = carry.session({3}, lambda step, state, layout: None)
    with pytest.raises(RuntimeError, match="does not carry its block states the way"):
        with torch.no_grad(), session.installed():
            model.forward(A, capture={Capability.LOGITS})
