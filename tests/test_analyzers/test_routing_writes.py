"""Rewriting the routing of a mixture-of-experts decoder: the override, ``expert_knockout``
and ``routing_patching``.

Pinned here, on the tiny real MoE stacks of ``tests/tiny_whitebox.py`` whose blocks take
their router's choice (transformers 5: a plain Qwen3-MoE, a Qwen3.5-MoE with a shared
expert, a looped Inkling 2 loop):

* the override against measurements that do not use it: experts switched off is the block's
  output without the routed part; the next-best experts are the ones the router ranks below
  its choice, in the order it picks in (a router with a per-expert correction does not pick
  by the scores it returns), and a router that picks by another rule is refused; a forced
  row is the donor's;
* it acts on the execution steps and token rows it was given and nowhere else, checks that
  each written choice reached the experts, and leaves nothing on the model;
* a router that returns its scores only is refused before any forward;
* the two analyzers: their own check, their readings against a recomputation, and who is
  offered them.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from evalrx.analyzers._internals.routing import (  # noqa: E402
    force_rows,
    keep_rows,
    pick_order,
    routing_capture,
    routing_override,
    routing_write_gap,
    send_to_next,
    switch_off,
)
from evalrx.analyzers._internals.targets import build_margin  # noqa: E402
from evalrx.analyzers.routing.expert_knockout import (  # noqa: E402
    ExpertKnockoutAnalyzer,
    bands_of,
    position_groups,
)
from evalrx.analyzers.routing.routing_patching import RoutingPatchingAnalyzer  # noqa: E402
from evalrx.core.analyzer import looped_stack_gap  # noqa: E402
from evalrx.core.capability import Capability, CapabilityError  # noqa: E402
from evalrx.core.case import CaseBatch, FailureCase, Inputs, Label  # noqa: E402
from evalrx.core.registry import registry  # noqa: E402
from tests.tiny_whitebox import HAS_INKLING_LOOP, MOE_FAMILIES, TinyVLM, image  # noqa: E402

#: Families whose blocks take the router's choice as returned (not Qwen3-MoE on transformers 4).
WRITABLE = tuple(family for family in MOE_FAMILIES if routing_write_gap(TinyVLM(family), "t") is None)


@pytest.fixture(scope="module", params=WRITABLE or [pytest.param(None, marks=pytest.mark.skip(
    reason="no mixture-of-experts block of this transformers takes its router's choice (needs >= 5)"))])
def moe(request):
    return TinyVLM(request.param)


@pytest.fixture(scope="module")
def inkling():
    if not HAS_INKLING_LOOP:
        pytest.skip("transformers has no Inkling 2 loop class (needs >= 5.24)")
    return TinyVLM("inkling2_loop")


def _batch(n: int = 4, with_image: bool = True) -> CaseBatch:
    return CaseBatch([FailureCase(id=f"c{i}", inputs=Inputs(prompt=f"what is shown here {i}",
                                                           image=image(i) if with_image else None),
                                  expected="x", label=Label.FAIL if i % 2 else Label.PASS) for i in range(n)])


def _logits(model, inputs, edits=None):
    if not edits:
        return model.forward(inputs, capture={Capability.LOGITS}).logits
    with routing_override(model, edits, "t") as override:
        logits = model.forward(inputs, capture={Capability.LOGITS}).logits
        override.verify()
    return logits


def _layers(model):
    module = model._loaded[0]
    return module.model.language_model.layers if hasattr(module.model, "language_model") else module.model.layers


def _without_routed(model, rows, layers=None):
    """Hooks that take the routed experts' part out of each block's output at token *rows*,
    without the override: what is left is what the block adds whatever the router says
    (the shared expert of Qwen3.5-MoE), or nothing."""
    handles = []
    for index, layer in enumerate(_layers(model)):
        if layers is not None and index not in layers:
            continue

        def hook(block, args, output):
            new = output.clone()
            if hasattr(block, "shared_expert"):
                flat = args[0].reshape(-1, args[0].shape[-1])
                shared = torch.sigmoid(block.shared_expert_gate(flat)) * block.shared_expert(flat)
                new[0, rows] = shared.reshape(output.shape)[0, rows].to(new.dtype)
            else:
                new[0, rows] = 0
            return new

        handles.append(layer.mlp.register_forward_hook(hook))
    return handles


# -- the override ------------------------------------------------------------------------------


def test_the_own_choice_written_back_is_the_run_and_nothing_stays_on_the_model(moe):
    inputs = _batch(1)[0].inputs
    clean = _logits(moe, inputs)
    with routing_capture(moe, "t") as session:
        moe.forward(inputs, capture=set())
        steps = session.router_steps
        session.take()
    with routing_override(moe, {step: keep_rows() for step in steps}, "t") as override:
        kept = moe.forward(inputs, capture={Capability.LOGITS}).logits
        assert override.applied == override.written == override.consumed == set(steps)
        override.verify()
        assert override.applied == set()                                    # emptied for the next forward
        with pytest.raises(RuntimeError, match="did not run in this forward"):
            override.verify()
    assert torch.equal(kept, clean)
    for layer in override.stack.layers:
        assert not layer.mlp.gate._forward_hooks and not layer.mlp.experts._forward_pre_hooks
    assert torch.equal(_logits(moe, inputs), clean)


def test_experts_switched_off_is_the_block_without_its_routed_part(moe):
    inputs = _batch(1)[0].inputs
    clean = _logits(moe, inputs)
    seq = clean.shape[0]
    with routing_capture(moe, "t") as session:
        moe.forward(inputs, capture=set())
        steps, stack_plan = session.router_steps, session.stack.plan
        session.take()
    for rows in ([seq - 1], list(range(3, 9)), list(range(seq))):
        edited = _logits(moe, inputs, {step: switch_off(rows) for step in steps})
        handles = _without_routed(moe, rows)
        try:
            by_hand = _logits(moe, inputs)
        finally:
            for handle in handles:
                handle.remove()
        assert torch.allclose(edited, by_hand, atol=1e-5)
        assert not torch.allclose(edited, clean, atol=1e-5)                 # the edit did something
    # one layer only: the other layers keep their routed experts
    layer = 2
    edited = _logits(moe, inputs, {step: switch_off([seq - 1]) for step in stack_plan.steps_of_layer(layer)})
    handles = _without_routed(moe, [seq - 1], layers={layer})
    try:
        assert torch.allclose(edited, _logits(moe, inputs), atol=1e-5)
    finally:
        for handle in handles:
            handle.remove()


def test_the_next_best_experts_are_the_ones_ranked_below_the_choice(moe):
    inputs = _batch(1)[0].inputs
    with routing_capture(moe, "t", raw=True) as session:
        moe.forward(inputs, capture=set())
        clean = session.take()
    step, rows = 0, [0, 4, 7]
    # the capture inside the override reads what the layer used
    with routing_override(moe, {step: send_to_next(rows)}, "t") as override, routing_capture(moe, "t") as session:
        moe.forward(inputs, capture=set())
        override.verify()
        used = session.take()
    before, after = clean[step], used[step]
    for row in range(before.chosen.shape[0]):
        own = set(before.chosen[row].tolist())
        if row not in rows:
            assert set(after.chosen[row].tolist()) == own
            continue
        ranked = [e for e in before.logits[row].argsort(descending=True).tolist() if e not in own]
        assert after.chosen[row].tolist() == ranked[:2]                     # best first
        assert not set(after.chosen[row].tolist()) & own
        # the factors of the original choice, strongest first
        assert torch.allclose(after.weights[row], before.weights[row].sort(descending=True).values, atol=1e-6)
    # step 0 reads the same states in both runs; the rewritten rows change what follows
    assert not torch.equal(used[1].logits, clean[1].logits)


def test_the_next_best_experts_follow_the_order_a_corrected_router_picks_in():
    """The Inkling 2 loop router picks the largest of ``score_fn(scores) + correction``. With a
    correction that is not zero (it is zero in a fresh tiny model, never in released weights)
    the experts just below its choice are the next ones of that order, not of the scores."""
    if not HAS_INKLING_LOOP:
        pytest.skip("transformers has no Inkling 2 loop class (needs >= 5.24)")
    model = TinyVLM("inkling2_loop")
    generator = torch.Generator().manual_seed(3)
    for layer in _layers(model):
        with torch.no_grad():
            layer.mlp.gate.e_score_correction_bias.copy_(torch.rand(8, generator=generator) - 0.5)
    inputs = _batch(1)[0].inputs
    with routing_capture(model, "t", raw=True) as session:
        model.forward(inputs, capture=set())
        plan, steps = session.stack.plan, session.router_steps
        clean = session.take()
    rows = [0, 4, 7]
    n_reordered = n_other_than_by_scores = 0
    for step in (steps[0], plan.step_of(2, 1), steps[-1]):                  # one of them a later pass
        gate = _layers(model)[plan.layer_of(step)].mlp.gate
        before = clean[step]
        order = torch.sigmoid(before.logits) + gate.e_score_correction_bias    # by hand
        assert torch.equal(pick_order(gate, before.logits), order)
        # the correction decides the choice: it is the top of the order, not always of the scores
        assert torch.equal(before.chosen.sort(-1).values, order.topk(2).indices.sort(-1).values)
        n_reordered += int((before.chosen.sort(-1).values != before.logits.topk(2).indices.sort(-1).values)
                           .any(-1).sum())
        with routing_override(model, {step: send_to_next(rows)}, "t") as override, \
                routing_capture(model, "t") as session:
            model.forward(inputs, capture=set())
            override.verify()
            after = session.take()[step]
        for row in rows:
            own = set(before.chosen[row].tolist())
            ranked = [e for e in order[row].argsort(descending=True).tolist() if e not in own]
            by_scores = [e for e in before.logits[row].argsort(descending=True).tolist() if e not in own]
            assert after.chosen[row].tolist() == ranked[:2]
            n_other_than_by_scores += ranked[:2] != by_scores[:2]
    assert n_reordered and n_other_than_by_scores                          # the case the scores get wrong


def test_a_router_that_picks_by_another_rule_is_refused_for_the_next_best(moe):
    inputs = _batch(1)[0].inputs
    router = _layers(moe)[0].mlp.gate
    assert torch.equal(pick_order(None, torch.ones(3, 8)), torch.ones(3, 8))
    # a router whose choice is not the best of the order rebuilt for it (one that picks within
    # groups of experts, say): here it hands its layer the two it scored lowest
    handle = router.register_forward_hook(
        lambda _m, _a, out: (out[0], out[1], out[0].float().topk(2, largest=False).indices))
    try:
        with pytest.raises(ValueError, match=r"did not choose the 2 best experts .* at 2 of 2 rows"):
            _logits(moe, inputs, {0: send_to_next([0, 4])})
        _logits(moe, inputs, {0: switch_off([0, 4])})                       # an edit that names no other expert
    finally:
        handle.remove()
    # scores that tie at the cut: whichever of them the router took is its choice
    tied = TinyVLM(moe.family)
    with torch.no_grad():
        _layers(tied)[0].mlp.gate.weight.zero_()
    with routing_override(tied, {0: send_to_next([0, 4])}, "t") as override, routing_capture(tied, "t") as session:
        tied.forward(inputs, capture=set())
        override.verify()
        used = session.take()[0]
    with routing_capture(tied, "t") as session:
        tied.forward(inputs, capture=set())
        own = session.take()[0]
    for row in (0, 4):
        assert not set(used.chosen[row].tolist()) & set(own.chosen[row].tolist())


def test_a_forced_row_is_the_donors_and_ones_own_rows_change_nothing(moe):
    a, b = _batch(2)[0].inputs, _batch(2)[1].inputs
    with routing_capture(moe, "t", raw=True) as session:
        clean_a = moe.forward(a, capture={Capability.LOGITS}).logits
        own = session.take()
        moe.forward(b, capture=set())
        donor = session.take()
    steps = sorted(own)
    seq = clean_a.shape[0]
    same = _logits(moe, a, {step: force_rows(list(range(seq)), own[step].raw) for step in steps})
    assert torch.equal(same, clean_a)
    rows = [1, seq - 1]
    with routing_override(moe, {s: force_rows(rows, donor[s].raw) for s in steps}, "t") as override, \
            routing_capture(moe, "t") as session:
        forced = moe.forward(a, capture={Capability.LOGITS}).logits
        override.verify()
        used = session.take()
    for step in steps:
        assert torch.equal(used[step].chosen[rows], donor[step].chosen[rows])
        assert torch.allclose(used[step].weights[rows], donor[step].weights[rows], atol=1e-6)
    untouched = [r for r in range(seq) if r not in rows]
    assert torch.equal(used[steps[0]].chosen[untouched], own[steps[0]].chosen[untouched])
    assert not torch.equal(forced, clean_a)
    with pytest.raises(ValueError, match="no raw routing to write"):
        force_rows(rows, None)
    with routing_capture(moe, "t", raw=True) as session:          # another length: not the same tokens
        moe.forward(Inputs(prompt="short"), capture=set())
        short = session.take()
    with pytest.raises(ValueError, match="must hold the same tokens"):
        _logits(moe, a, {steps[0]: force_rows(rows, short[steps[0]].raw)})


def test_an_edit_acts_on_one_execution_of_a_looped_layer(inkling):
    inputs = _batch(1)[0].inputs
    with routing_capture(inkling, "t") as session:
        clean = inkling.forward(inputs, capture={Capability.LOGITS}).logits
        plan = session.stack.plan
        session.take()
    seq = clean.shape[0]
    second_pass = plan.step_of(2, 1)                                        # layer 2, its second execution
    assert plan.labels()[second_pass] == "L2@2"
    with routing_override(inkling, {second_pass: switch_off(list(range(seq)))}, "t") as override, \
            routing_capture(inkling, "t", raw=True) as session:
        edited = inkling.forward(inputs, capture={Capability.LOGITS}).logits
        override.verify()
        used = session.take()
    assert float(used[second_pass].raw[0].abs().max()) == 0.0
    for step in plan.steps_of_layer(2):
        if step != second_pass:
            assert float(used[step].raw[0].abs().min()) > 0.0               # the other passes kept their experts
    assert not torch.allclose(edited, clean, atol=1e-5)
    with inkling.at_loop_passes(1):                                         # the step does not exist at one pass
        with pytest.raises(ValueError, match="outside"):
            with routing_override(inkling, {plan.n_steps - 1: keep_rows()}, "t"):
                pass


def test_a_written_choice_that_does_not_reach_the_experts_is_caught(moe):
    inputs = _batch(1)[0].inputs
    router = _layers(moe)[0].mlp.gate
    with routing_override(moe, {0: switch_off([0])}, "t") as override:
        # something after the override hands the layer other tensors
        handle = router.register_forward_hook(lambda _m, _a, out: (out[0], out[1].clone(), out[2].clone()))
        try:
            moe.forward(inputs, capture=set())
        finally:
            handle.remove()
        with pytest.raises(RuntimeError, match="did not hand the written routing to their experts"):
            override.verify()
    with pytest.raises(ValueError, match="changed the shape of the routing"):
        _logits(moe, inputs, {0: lambda call: (call.weights[:, :1], call.chosen[:, :1])})
    with pytest.raises(ValueError, match="names token row"):
        _logits(moe, inputs, {0: switch_off([10_000])})


def test_a_router_that_returns_its_scores_only_cannot_be_rewritten():
    model = TinyVLM("qwen3_moe")
    _layers(model)[1].mlp.gate = torch.nn.Linear(32, 8, bias=False)         # the transformers 4 layout
    gap = routing_write_gap(model, "expert_knockout")
    assert "bare linear layer" in gap and "1" in gap
    assert ExpertKnockoutAnalyzer().config_gap(model) == gap
    assert "bare linear layer" in RoutingPatchingAnalyzer().config_gap(model)
    with pytest.raises(ValueError, match="bare linear layer"):
        with routing_override(model, {0: keep_rows()}, "expert_knockout"):
            pass
    with pytest.raises(ValueError, match="bare linear layer"):
        ExpertKnockoutAnalyzer().run(model, _batch(1))
    dense = TinyVLM("qwen2_5_vl")
    assert "has a router" in routing_write_gap(dense, "t")


# -- expert_knockout ---------------------------------------------------------------------------


def test_the_bands_and_the_position_groups():
    assert bands_of(list(range(10)), 3) == [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]]
    assert bands_of([4, 7], 3) == [[4], [7]]                                # never an empty band
    assert bands_of(list(range(6)), 1) == [list(range(6))]
    assert position_groups(8, [2, 3, 4]) == {"last": [7], "media": [2, 3, 4], "text": [0, 1, 5, 6]}
    assert position_groups(3, []) == {"last": [2], "text": [0, 1]}
    assert position_groups(1, []) == {"last": [0]}


def test_expert_knockout_reports_what_a_recomputation_gives(moe):
    batch = _batch(4)
    result = ExpertKnockoutAnalyzer(n_bands=2, min_effect=1e-6).run(moe, batch)
    findings = result.findings
    assert findings["n_cases_analyzed"] == 4 and findings["n_skipped"] == 0
    assert (findings["n_experts"], findings["top_k"]) == (8, 2)
    assert findings["patch_fidelity"]["faithful"] and findings["patch_fidelity"]["max_diff"] == 0.0
    assert len(findings["bands"]) == 2 and sum(b["n_steps"] for b in findings["bands"]) == findings["n_router_steps"]
    assert findings["media_slot"] == "image"
    assert set(findings["drop_by_band"]) == {"all", "fail", "pass"}
    assert set(findings["drop_by_band"]["all"]) == {"last", "media", "text"}
    with routing_capture(moe, "t") as session:
        moe.forward(batch[0].inputs, capture=set())
        steps = session.router_steps
        session.take()
    bands = bands_of(steps, 2)
    assert result.artifacts["bands"] == [[session.stack.plan.labels()[s] for s in band] for band in bands]
    for case, row in zip(batch, findings["per_case"]):
        clean = _logits(moe, case.inputs)[-1:].float()
        margin, _ = build_margin("prediction", clean, model=moe, case=case)
        seq = _logits(moe, case.inputs).shape[0]
        groups = position_groups(seq, list(range(3, 19)))
        assert row["ek_margin"] == pytest.approx(margin.value(clean), abs=1e-4)
        for name, positions in groups.items():
            for kind, make in (("off", switch_off), ("next", send_to_next)):
                drops = [margin.value(clean) - margin.value(
                    _logits(moe, case.inputs, {s: make(positions) for s in band})[-1:].float()) for band in bands]
                assert row[f"ek_{kind}_{name}"] == pytest.approx(sum(drops) / 2, abs=2e-4)
                assert result.artifacts["drops"][case.id][name][kind] == pytest.approx(drops, abs=2e-4)
            off, nxt = row[f"ek_off_{name}"], row[f"ek_next_{name}"]
            if off >= 1e-6:
                assert row[f"ek_specificity_{name}"] == pytest.approx(nxt / off, abs=1e-3)
            else:
                assert f"ek_specificity_{name}" not in row                  # never a ratio over nothing
    means = findings["drop_by_band"]["all"]["last"]["off"]
    per_case = [result.artifacts["drops"][c.id]["last"]["off"] for c in batch]
    assert means == pytest.approx([sum(col) / 4 for col in zip(*per_case)], abs=1e-3)


def test_expert_knockout_without_media_and_its_arguments(moe):
    findings = ExpertKnockoutAnalyzer(n_bands=1, max_cases=2).run(moe, _batch(4, with_image=False)).findings
    assert findings["n_cases_analyzed"] == 2 and findings["media_slot"] is None
    assert "ek_off_media" not in findings["per_case"][0] and "ek_off_text" in findings["per_case"][0]
    assert len(findings["bands"]) == 1
    gold = ExpertKnockoutAnalyzer(n_bands=1, target="gold").run(moe, _batch(1)).findings
    assert gold["target"] == "gold" and gold["n_cases_analyzed"] == 1
    for bad in ({"n_bands": 0}, {"min_effect": 0.0}, {"min_effect": -1.0}):
        with pytest.raises(ValueError):
            ExpertKnockoutAnalyzer(**bad)


def test_expert_knockout_on_a_looped_stack_cuts_the_executions_into_bands(inkling):
    findings = ExpertKnockoutAnalyzer().run(inkling, _batch(2)).findings
    assert findings["n_router_steps"] == 10 and findings["execution"]["passes"] == 3
    assert [(b["first"], b["last"], b["n_steps"]) for b in findings["bands"]] == [
        ("L0", "L3@1", 4), ("L2@2", "L2@3", 3), ("L3@3", "L5", 3)]
    assert findings["patch_fidelity"]["faithful"]


# -- routing_patching --------------------------------------------------------------------------


def test_routing_patching_reports_shares_overlaps_and_its_check(moe):
    findings = RoutingPatchingAnalyzer(min_effect=1e-6).run(moe, _batch(4)).findings
    assert findings["n_cases_analyzed"] == 4 and findings["corruption"] == "noise"
    assert findings["patch_fidelity"]["faithful"] and findings["patch_fidelity"]["max_diff"] == 0.0
    assert findings["chance_overlap"] == pytest.approx(0.1786, abs=1e-4)
    assert set(findings["mean_overlap"]) == {"media", "text", "last"}
    # noise on the media tokens re-routes them more than the text that follows
    assert findings["mean_overlap"]["media"] < findings["mean_overlap"]["text"] <= 1.0
    assert findings["n_traced"] >= 1 and findings["frac_traceable"] == findings["n_traced"] / 4
    for row in findings["per_case"]:
        assert 0.0 <= row["rp_overlap_media"] <= 1.0
        if row["rp_effect_traceable"]:
            assert {f"rp_{kind}_{name}" for kind in ("carry", "restore")
                    for name in ("all", "media", "text", "last")} <= set(row)
        else:
            assert "rp_carry_all" not in row
    shares = findings["mean_share_by_group"]["all"]
    assert set(shares) == {"carry", "restore"} and set(shares["carry"]) == {"all", "media", "text", "last"}
    again = RoutingPatchingAnalyzer(min_effect=1e-6).run(moe, _batch(4)).findings
    assert again["per_case"] == findings["per_case"]                        # the noise is seeded per case
    other = RoutingPatchingAnalyzer(min_effect=1e-6, seed=1).run(moe, _batch(4)).findings
    assert other["per_case"] != findings["per_case"]


def test_routers_that_ignore_their_input_carry_nothing(moe):
    """Every router's weight set to zero: all scores tie, every token gets the same experts in
    both runs, and exchanging the choices changes nothing. The media still matter."""
    model = TinyVLM(moe.family)
    for layer in _layers(model):
        with torch.no_grad():
            layer.mlp.gate.weight.zero_()
    findings = RoutingPatchingAnalyzer(min_effect=1e-9).run(model, _batch(3)).findings
    assert findings["mean_overlap"] == {"media": 1.0, "text": 1.0, "last": 1.0}
    traced = [row for row in findings["per_case"] if row["rp_effect_traceable"]]
    assert traced
    for row in traced:
        for name in ("all", "media", "text", "last"):
            assert row[f"rp_carry_{name}"] == 0.0 and row[f"rp_restore_{name}"] == 0.0


def test_routing_patching_needs_media_and_a_traceable_effect(moe):
    with pytest.raises(ValueError, match="no_media_tokens"):
        RoutingPatchingAnalyzer().run(moe, _batch(2, with_image=False))
    # nothing moves the margin by 1000 logits: the effect and the overlaps are still reported
    findings = RoutingPatchingAnalyzer(min_effect=1000.0).run(moe, _batch(2)).findings
    assert findings["n_traced"] == 0 and findings["mean_share_by_group"] == {}
    assert "rp_media_effect" in findings["per_case"][0] and "rp_overlap_media" in findings["per_case"][0]
    for bad in ({"corruption": "blur"}, {"min_effect": 0.0}):
        with pytest.raises(ValueError):
            RoutingPatchingAnalyzer(**bad)


# -- who is offered them -----------------------------------------------------------------------


def test_only_mixture_of_experts_models_are_offered_the_two(moe):
    for cls in (ExpertKnockoutAnalyzer, RoutingPatchingAnalyzer):
        assert cls.name in registry.analyzers.names_compatible_with(moe)
        assert looped_stack_gap(cls, moe) is None                           # both address execution steps
        assert cls().config_gap(moe) is None
    dense = TinyVLM("qwen2_5_vl")
    for cls in (ExpertKnockoutAnalyzer, RoutingPatchingAnalyzer):
        assert cls.name not in registry.analyzers.names_compatible_with(dense)
        with pytest.raises(CapabilityError):
            cls().run(dense, _batch(1))
    assert RoutingPatchingAnalyzer.writes_residual and not ExpertKnockoutAnalyzer.writes_residual
    assert RoutingPatchingAnalyzer.requires_modalities == frozenset({"image", "video", "audio"})
