"""Expert routing of a mixture-of-experts decoder: the capture and ``router_usage``.

Pinned here, on the tiny real MoE stacks of ``tests/tiny_whitebox.py`` (a plain
Qwen3-MoE; a looped Inkling 2 loop on transformers >= 5.24):

* the capture reads every layer execution's router by step, takes the model's own choice
  where the router returns it, and changes nothing in the forward;
* a router that returns its scores only is read as the layer reads it (top-k of the softmax);
* the readings against an independent measurement, the pass overlap of a looped layer among them;
* the FAIL / PASS comparison comes with its shuffled-label line;
* who is offered the analyzer, and which specs ``hf_local`` gives the capability.
"""

from __future__ import annotations

import math
from itertools import combinations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from evalrx.analyzers._internals.routing import _read, routing_capture  # noqa: E402
from evalrx.analyzers.routing.router_usage import (  # noqa: E402
    RouterUsageAnalyzer,
    chance_overlap,
    js_divergence,
)
from evalrx.core.analyzer import looped_stack_gap  # noqa: E402
from evalrx.core.capability import Capability, CapabilityError  # noqa: E402
from evalrx.core.case import CaseBatch, FailureCase, Inputs, Label  # noqa: E402
from evalrx.core.registry import registry  # noqa: E402
from tests.tiny_whitebox import HAS_INKLING_LOOP, MOE_FAMILIES, TinyVLM, image  # noqa: E402


@pytest.fixture(scope="module", params=MOE_FAMILIES)
def moe(request):
    return TinyVLM(request.param)


@pytest.fixture(scope="module")
def inkling():
    if not HAS_INKLING_LOOP:
        pytest.skip("transformers has no Inkling 2 loop class (needs >= 5.24)")
    return TinyVLM("inkling2_loop")


def _batch(n: int = 6, with_image: bool = True) -> CaseBatch:
    return CaseBatch([FailureCase(id=f"c{i}", inputs=Inputs(prompt=f"what is shown here {i}",
                                                           image=image(i) if with_image else None),
                                  expected="x", label=Label.FAIL if i % 2 else Label.PASS) for i in range(n)])


# -- the capture -------------------------------------------------------------------------------


def test_the_capture_reads_every_execution_and_leaves_the_forward_alone(moe):
    inputs = _batch(1)[0].inputs
    clean = moe.forward(inputs, capture={Capability.LOGITS}).logits
    with routing_capture(moe, "t") as session:
        trace = moe.forward(inputs, capture={Capability.LOGITS})
        routing = session.take()
        assert session.steps == {}                      # emptied for the next forward
        with pytest.raises(RuntimeError, match="did not run in this forward"):
            session.take()
    assert torch.equal(trace.logits, clean)
    plan = session.stack.plan
    assert sorted(routing) == list(range(plan.n_steps)) == session.router_steps
    for read in routing.values():
        assert read.logits.shape == (trace.seq_len, 8) and read.chosen.shape == (trace.seq_len, 2)
        assert read.n_experts == 8 and read.top_k == 2
        assert torch.allclose(read.weights.sum(-1), torch.ones(trace.seq_len))
        assert all(len(set(row)) == 2 for row in read.chosen.tolist())      # two different experts per token
        assert read.membership().sum(-1).tolist() == [2] * trace.seq_len
        assert float(read.load().sum()) == 2 * trace.seq_len
        assert float(read.load([0, 1]).sum()) == 4
    assert all(not router._forward_hooks for router in session.routers)     # nothing left on the model


def test_a_looped_layer_is_read_once_per_pass_with_the_models_own_scores(inkling):
    inputs = _batch(1)[0].inputs
    module = inkling._loaded[0]
    for passes in (1, 3, 5):
        with inkling.at_loop_passes(passes), routing_capture(inkling, "t") as session:
            trace = inkling.forward(inputs, capture=set())
            routing = session.take()
            with torch.no_grad():
                own = module(input_ids=torch.tensor([trace.token_ids]), output_router_logits=True).router_logits
            session.take()
        assert len(routing) == len(own) == 4 + 2 * passes
        assert session.stack.plan.labels()[2:4] == ["L2@1", "L3@1"]
        for step, logits in enumerate(own):
            assert torch.allclose(routing[step].logits, logits.float())
    # the passes of one layer route differently (else an overlap of 1 would say nothing)
    assert not torch.equal(routing[2].chosen.sort(-1).values, routing[4].chosen.sort(-1).values)


def test_a_router_that_returns_scores_only_is_read_as_its_layer_reads_it():
    logits = torch.tensor([[0.0, 3.0, 1.0, 2.0], [5.0, 0.0, 0.0, 4.0]])
    read = _read(logits, top_k=2)
    assert read.chosen.tolist() == [[1, 3], [0, 3]]
    assert torch.allclose(read.weights.sum(-1), torch.ones(2))
    scores = torch.softmax(logits, -1)
    assert read.weights[0, 0] == pytest.approx(float(scores[0, 1] / (scores[0, 1] + scores[0, 3])))
    with pytest.raises(ValueError, match="how many experts a token is sent to"):
        _read(logits, top_k=None)
    # a router that returns its choice: taken as given, even where the scores would rank otherwise
    given = _read((logits, torch.tensor([[2.0, 6.0], [1.0, 1.0]]), torch.tensor([[2, 0], [1, 2]])), top_k=None)
    assert given.chosen.tolist() == [[2, 0], [1, 2]]
    assert given.weights.tolist() == [[0.25, 0.75], [0.5, 0.5]]


def test_layers_without_a_router_have_no_entry_and_a_dense_model_is_refused():
    model = TinyVLM("qwen3_moe")
    config = model._loaded[0].config
    config.decoder_sparse_step = 2                      # MoE at layers 1, 3, 5 only
    torch.manual_seed(0)
    model._hf = (transformers.Qwen3MoeForCausalLM._from_config(config, attn_implementation="eager").eval(),
                 model._hf[1])
    with routing_capture(model, "t") as session:
        model.forward(_batch(1)[0].inputs, capture=set())
        assert sorted(session.take()) == session.router_steps == [1, 3, 5]
    findings = RouterUsageAnalyzer().run(model, _batch(2)).findings
    assert findings["n_router_steps"] == 3 and findings["n_layers"] == 6
    assert [row["site"] for row in findings["by_step"]] == ["L1", "L3", "L5"]
    dense = TinyVLM("qwen2_5_vl")
    with pytest.raises(ValueError, match="no decoder layer of tiny-qwen2_5_vl has a router"):
        with routing_capture(dense, "router_usage"):
            pass


# -- the readings ------------------------------------------------------------------------------


def test_the_two_reference_numbers():
    same, apart = torch.tensor([3.0, 1.0, 0.0]), torch.tensor([0.0, 0.0, 5.0])
    assert js_divergence(same, same * 7) == pytest.approx(0.0, abs=1e-9)
    assert js_divergence(same, apart) == pytest.approx(1.0)
    assert js_divergence(same, torch.zeros(3)) is None
    # the mean Jaccard overlap of two independent choices of k of n, by enumeration
    for n, k in ((8, 2), (6, 3), (5, 5)):
        sets = [set(c) for c in combinations(range(n), k)]
        brute = sum(len(a & b) / len(a | b) for a in sets for b in sets) / len(sets) ** 2
        assert chance_overlap(n, k) == pytest.approx(brute)


def test_the_readings_match_an_independent_measurement(inkling):
    batch = _batch(3)
    findings = RouterUsageAnalyzer().run(inkling, batch).findings
    assert (findings["n_experts"], findings["top_k"], findings["n_router_steps"]) == (8, 2, 10)
    assert findings["execution"]["passes"] == 3 and findings["media_slot"] == "image"
    assert findings["chance_overlap"] == pytest.approx(chance_overlap(8, 2), abs=1e-4)
    module = inkling._loaded[0]
    for case, row in zip(batch, findings["per_case"]):
        trace = inkling.forward(case.inputs, capture=set())
        with torch.no_grad():
            own = module(input_ids=torch.tensor([trace.token_ids]), output_router_logits=True).router_logits
        # the router's correction bias is zero here, so the choice is the two best scores
        chosen = [set_rows(logits) for logits in own]
        media = set(trace.token_type_map.image_pos)
        entropy, used, overlap, at_answer, js = [], [], [], [], []
        for step, sets in enumerate(chosen):
            counts = [sum(e in s for s in sets) for e in range(8)]
            share = [c / sum(counts) for c in counts if c]
            entropy.append(-sum(p * math.log(p) for p in share) / math.log(8))
            used.append(len(share) / 8)
            media_load = torch.tensor([float(sum(e in s for i, s in enumerate(sets) if i in media)) for e in range(8)])
            text_load = torch.tensor([float(sum(e in s for i, s in enumerate(sets) if i not in media))
                                      for e in range(8)])
            js.append(js_divergence(media_load, text_load))
        for first, second in ((2, 4), (4, 6), (3, 5), (5, 7)):      # L2 and L3, passes 1-2 and 2-3
            pairs = [len(a & b) / len(a | b) for a, b in zip(chosen[first], chosen[second])]
            overlap.append(sum(pairs) / len(pairs))
            at_answer.append(pairs[-1])
        assert row["n_tokens"] == trace.seq_len
        assert row["ru_load_entropy"] == pytest.approx(sum(entropy) / 10, abs=1e-3)
        assert row["ru_experts_used"] == pytest.approx(sum(used) / 10, abs=1e-3)
        assert row["ru_media_text_js"] == pytest.approx(sum(js) / 10, abs=1e-3)
        assert row["ru_pass_overlap"] == pytest.approx(sum(overlap) / 4, abs=1e-3)
        assert row["ru_pass_overlap_answer"] == pytest.approx(sum(at_answer) / 4, abs=1e-3)
        assert 0.5 <= row["ru_top_weight"] <= 1.0                   # the stronger of two weights that sum to 1
    assert set(findings["pass_overlap_by_pair"]) == {"1-2", "2-3"}
    assert set(findings["pass_overlap_by_layer"]) == {"L2", "L3"}
    assert findings["mean_pass_overlap"] == pytest.approx(
        sum(r["ru_pass_overlap"] for r in findings["per_case"]) / 3, abs=1e-3)


def set_rows(logits):
    return [set(row) for row in torch.topk(torch.sigmoid(logits.float()), 2, dim=-1).indices.tolist()]


def test_a_plain_stack_or_one_pass_has_no_pass_overlap(inkling):
    plain = RouterUsageAnalyzer().run(TinyVLM("qwen3_moe"), _batch(2)).findings
    assert "execution" not in plain and "mean_pass_overlap" not in plain
    assert "ru_pass_overlap" not in plain["per_case"][0]
    with inkling.at_loop_passes(1):
        once = RouterUsageAnalyzer().run(inkling, _batch(2)).findings
    assert once["n_router_steps"] == 6 and "mean_pass_overlap" not in once


def test_text_only_cases_have_no_media_reading(moe):
    findings = RouterUsageAnalyzer().run(moe, _batch(2, with_image=False)).findings
    assert "media_slot" not in findings and "ru_media_text_js" not in findings["per_case"][0]


def test_fail_against_pass_comes_with_its_shuffled_line(moe):
    findings = RouterUsageAnalyzer(n_shuffles=40, seed=3).run(moe, _batch(6)).findings
    observed, shuffled = findings["fail_pass_load_js"], findings["fail_pass_load_js_shuffled"]
    assert 0.0 <= observed <= 1.0 and 0.0 < shuffled <= findings["fail_pass_load_js_shuffled_p95"]
    assert 0.0 <= findings["fail_pass_shuffles_above"] <= 1.0
    again = RouterUsageAnalyzer(n_shuffles=40, seed=3).run(moe, _batch(6)).findings
    assert again["fail_pass_load_js_shuffled"] == shuffled
    # not reported with fewer than two cases of a label, or when switched off
    assert "fail_pass_load_js" not in RouterUsageAnalyzer().run(moe, _batch(3)).findings
    assert "fail_pass_load_js" not in RouterUsageAnalyzer(n_shuffles=0).run(moe, _batch(6)).findings
    with pytest.raises(ValueError, match="n_shuffles"):
        RouterUsageAnalyzer(n_shuffles=-1)


# -- who is offered it -------------------------------------------------------------------------


def test_only_a_model_whose_routing_can_be_read_is_offered_it(moe):
    assert "router_usage" in registry.analyzers.names_compatible_with(moe)
    assert looped_stack_gap(RouterUsageAnalyzer, moe) is None        # it addresses execution steps
    dense = TinyVLM("qwen2_5_vl")
    assert "router_usage" not in registry.analyzers.names_compatible_with(dense)
    with pytest.raises(CapabilityError):
        RouterUsageAnalyzer().run(dense, _batch(1))


def test_hf_local_gives_the_capability_to_the_specs_that_locate_a_router():
    from evalrx.models.backends.base import RuntimeConfig
    from evalrx.models.compose import compose
    from evalrx.specs import get_spec, list_specs

    specs = [get_spec(key) for key in list_specs()]
    routed = {spec.key for spec in specs if not spec.api_only
              and Capability.ROUTING in compose(spec, "hf_local", RuntimeConfig()).capabilities}
    assert routed == {spec.key for spec in specs if not spec.api_only and spec.is_moe and spec.module_paths.router}
    assert {"tml-d24-varloop", "inkling-2-mini", "qwen3-30b-a3b", "qwen3.6-35b-a3b", "qwen3.6-35b-a3b-vl"} <= routed
    assert "qwen3.5-2b" not in routed and "dory1.0-4b" not in routed
