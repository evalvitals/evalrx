"""The triage layers a model's architecture adds: the white-box pass-count layers of a looped
model (``pass_lens``, ``pass_patching``) and the routing layers of a mixture of experts
(``router_usage``, which reads the routers' choices, then ``expert_knockout`` and
``routing_patching``, which rewrite them).

None of them is part of ``LAYERS``; ``rules.layers_for`` adds them by capability. The runs
here are on the tiny real stacks of ``tests/tiny_whitebox.py`` with scripted answers: the
routes come from the answers, the layers' readings from the stacks.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from evalrx.core.capability import Capability  # noqa: E402
from evalrx.core.case import CaseBatch, FailureCase, Inputs, Label  # noqa: E402
from evalrx.core.registry import registry  # noqa: E402
from evalrx.eval_agent.triage import LAYERS, run_triage  # noqa: E402
from evalrx.eval_agent.triage.actions import OK  # noqa: E402
from evalrx.eval_agent.triage.executor import gate  # noqa: E402
from evalrx.eval_agent.triage.explanations import CARDS, label_bound  # noqa: E402
from evalrx.eval_agent.triage.rules import (  # noqa: E402
    LOOP_LAYERS,
    ROUTING_LAYERS,
    candidate_steps,
    layers_for,
    with_loop_layers,
    with_routing_layers,
)
from tests.tiny_whitebox import (  # noqa: E402
    HAS_DORY,
    HAS_INKLING_LOOP,
    HAS_QWEN3_5_MOE,
    INKLING_DEEP,
    TinyVLM,
    image,
)

needs_inkling = pytest.mark.skipif(not HAS_INKLING_LOOP, reason="transformers has no Inkling 2 loop class")
PASS_KEYS = ("pass_lens", "pass_patching", "pass_patching_more")
ROUTING_KEYS = ("router_usage", "expert_knockout", "routing_patching")


class _Scripted(TinyVLM):
    """A tiny stack whose generated answers are scripted: "plain" questions are answered right,
    every other one wrong; a "waver" question says "Yes" on every second sampled draw."""

    def generate(self, inputs, **kwargs) -> str:
        prompt = str(getattr(inputs, "prompt", inputs))
        if "waver" in prompt and kwargs.get("temperature"):
            self.draws = getattr(self, "draws", {})
            self.draws[prompt] = self.draws.get(prompt, 0) + 1
            if self.draws[prompt] % 2:
                return "Yes"
        return "Yes" if "plain" in prompt else "No"


class _Sees(_Scripted):
    """... and whose answer follows the image: shown another image than the question's own
    (``own``: prompt -> image bytes), it gives another answer. Its cases are not route N."""

    own: dict = {}

    def generate(self, inputs, **kwargs) -> str:
        shown, own = getattr(inputs, "image", None), self.own.get(str(getattr(inputs, "prompt", inputs)))
        if shown is not None and own is not None and shown.tobytes() != own:
            return "Maybe"
        return super().generate(inputs, **kwargs)


def _image_cases() -> CaseBatch:
    """Six stable errors and six right answers, every case with an image of its own."""
    done = {"finish_reason": "stop"}
    cases = []
    for i in range(6):
        for j, (kind, observed, label) in enumerate((("stuck", "No", Label.FAIL), ("plain", "Yes", Label.PASS))):
            cases.append(FailureCase(id=f"{kind}{i}", inputs=Inputs(prompt=f"Q{i} {kind}?", image=image(2 * i + j)),
                                     expected="Yes", observed=observed, label=label, metadata=dict(done)))
    return CaseBatch(cases)


def _cases(kinds: tuple[str, ...] = ("stuck",)) -> CaseBatch:
    done = {"finish_reason": "stop"}
    cases = []
    for i in range(6):
        for kind in kinds:
            cases.append(FailureCase(id=f"{kind}{i}", inputs=Inputs(prompt=f"Q{i} {kind}?"), expected="Yes",
                                     observed="No", label=Label.FAIL, metadata=dict(done)))
        for kind in ("plain", "plain-too")[:len(kinds)]:
            cases.append(FailureCase(id=f"{kind}{i}", inputs=Inputs(prompt=f"Q{i} {kind}?"), expected="Yes",
                                     observed="Yes", label=Label.PASS, metadata=dict(done)))
    return CaseBatch(cases)


def _triage(tmp_path, model, cases=None, **kwargs):
    ident = {"spec": model.spec.key, "arch": {"loop_passes": model.loop_passes()},
             "generation": {"max_new_tokens": 16}}
    return run_triage(model, cases if cases is not None else _cases(), out_dir=tmp_path, model_identity=ident,
                      n_fail=12, task_kind="yes_no", host_assumed_finish=True, scheduler="rules",
                      layers=layers_for(model.capabilities), progress=None, max_actions=40,
                      analyzer_kwargs={"self_consistency": {"gen_kwargs": {"temperature": 1.0}}}, **kwargs)


def _layer(report, rule_id):
    return next(x for r in report["routes"] for x in r["layers"] if x["rule_id"] == rule_id)


def _follow_ups(report):
    return {(f["key"], f["rule_id"]): f for f in report["follow_ups"]}


# -- the rules ---------------------------------------------------------------------------


def test_a_model_gets_the_layers_its_capabilities_can_answer_and_no_other():
    plain = {Capability.GENERATE, Capability.LOGITS, Capability.HIDDEN_STATES}
    assert layers_for(plain) is LAYERS and layers_for(None) is LAYERS
    assert layers_for(plain | {Capability.LOOP_PASSES}) == with_loop_layers(LAYERS)
    assert layers_for(plain | {Capability.ROUTING}) == with_routing_layers(LAYERS)
    both = layers_for(plain | {Capability.LOOP_PASSES, Capability.ROUTING})
    assert both == with_routing_layers(with_loop_layers(LAYERS))
    # the routing layers are the last questions of their route, whatever else the route was
    # given: the read, then the two that rewrite
    assert [x.rule_id for x in both if x.route == "S"] == [
        "Sb", "Sp", "S1", "S2", "S3", "Sl", "Sx", "Sr", "Sk", "Sw"]
    assert [x.rule_id for x in with_routing_layers() if x.route == "S"] == [
        "Sb", "S1", "S2", "S3", "Sr", "Sk", "Sw"]
    assert {x.route for x in ROUTING_LAYERS} == {"S"}
    added = {x.rule_id for x in (*LOOP_LAYERS, *ROUTING_LAYERS)}
    assert [x for x in both if x.rule_id not in added] == list(LAYERS)
    assert not {"pass_lens", "pass_patching", *ROUTING_KEYS} & {s.analyzer for s in candidate_steps(LAYERS)}


def test_the_white_box_pass_steps_are_shared_by_routes_u_and_s_and_read_the_first_token():
    by_rule = {x.rule_id: x.candidates for x in LOOP_LAYERS}
    (ul,), (sl,) = by_rule["Ul"], by_rule["Sl"]
    assert ul.name == sl.name == "pass_lens" and ul.config == sl.config == {"target": "prediction"}
    assert (ul.route, sl.route) == ("Ul", "Sl")
    for ux, sx in zip(by_rule["Ux"], by_rule["Sx"]):
        assert ux.name == sx.name and ux.config == sx.config and (ux.route, sx.route) == ("Ux", "Sx")
    # one pass fewer first; one pass more where the run has no such count
    assert [(s.name, s.config) for s in by_rule["Sx"]] == [("pass_patching", {"donor": "fewer"}),
                                                           ("pass_patching_more", {"donor": "more"})]
    for step in (ul, sl, *by_rule["Ux"], *by_rule["Sx"]):
        assert step.first_token and step.reuse and not step.needs_answer
    assert all(s.fidelity_check == "patch" for s in (*by_rule["Ux"], *by_rule["Sx"]))
    # both donors give one kind of evidence: once one has answered the layer the other is redundant
    assert len({s.evidence_kind for s in by_rule["Sx"]}) == 1
    (sr,) = ROUTING_LAYERS[0].candidates
    assert (sr.name, sr.config, sr.first_token, sr.reuse) == ("router_usage", {"n_shuffles": 0}, False, True)


def test_the_steps_that_rewrite_the_routing_check_themselves_and_read_the_first_token():
    by_rule = {x.rule_id: x.candidates for x in ROUTING_LAYERS}
    assert list(by_rule) == ["Sr", "Sk", "Sw"]
    (sk,), (sw,) = by_rule["Sk"], by_rule["Sw"]
    assert (sk.name, sw.name) == ("expert_knockout", "routing_patching")
    for step in (sk, sw):
        assert step.config == {"target": "prediction"} and step.fidelity_check == "patch"
        assert step.first_token and step.reuse and not step.needs_answer and step.caveat
    assert by_rule["Sr"][0].fidelity_check is None                         # a read edits nothing
    # three questions asked three ways: none makes another redundant
    assert len({s.evidence_kind for s in (by_rule["Sr"][0], sk, sw)}) == 3
    # the forwards a case can cost: the run and the check, then 3 groups x 2 rewrites x 3 bands;
    # clean, noised and the check, then 4 groups x 2 directions
    assert (sk.calls_per_case, sw.calls_per_case) == ({"forward": 2 + 3 * 2 * 3}, {"forward": 3 + 4 * 2})


def test_the_new_steps_are_carded_with_readings_their_analyzers_report_and_none_reads_the_gold():
    steps = candidate_steps((*LOOP_LAYERS, *ROUTING_LAYERS))
    assert {s.name for s in steps} == {"loop_contrast", *PASS_KEYS, *ROUTING_KEYS}
    assert label_bound(steps) == []
    for step in steps:
        if step.analyzer == "loop_contrast":
            continue    # its card reads fields the triage derives from the outputs
        documented = set(registry.analyzers.get(step.analyzer).signal_docs)
        assert {m.field for m in CARDS[step.name]} <= documented, step.name
    assert [m.field for m in CARDS["pass_patching"]] == [m.field for m in CARDS["pass_patching_more"]]
    assert "one pass fewer" in CARDS["pass_patching"][0].meaning
    assert "one pass more" in CARDS["pass_patching_more"][0].meaning
    # a drop in logits is carded with the share beside it, and says what a smaller margin does to it
    knockout = {m.field: m for m in CARDS["expert_knockout"]}
    assert "a smaller margin has less to lose" in knockout["ek_off_last"].meaning
    assert {"ek_specificity_last", "ek_specificity_media", "ek_specificity_text"} <= set(knockout)
    assert knockout["ek_next_flips"].kind == "rate"
    assert "ek_margin" not in knockout and "rp_margin_clean" not in {m.field for m in CARDS["routing_patching"]}


# -- a looped mixture of experts: every added layer runs -----------------------------------------


@needs_inkling
def test_a_stable_error_of_a_looped_mixture_of_experts_is_read_at_its_pass_counts_and_its_routers(tmp_path):
    model = _Scripted(INKLING_DEEP)
    report = _triage(tmp_path, model)
    assert {tuple(r["routes"]) for r in report["cases"] if r["label"] == "fail"} == {("S",)}
    assert [(_layer(report, rule)["state"], _layer(report, rule)["via"]) for rule in ("Sl", "Sx", "Sr")] == [
        ("done", "pass_lens"), ("done", "pass_patching"), ("done", "router_usage")]
    # the routed experts are rewritten at every execution of a looped layer; no case has media
    assert (_layer(report, "Sk")["state"], _layer(report, "Sk")["via"]) == ("done", "expert_knockout")
    assert _layer(report, "Sw")["state"] == "exhausted"
    assert report["checks"]["fidelity_states"]["expert_knockout"] == ["passed"]
    rows = _follow_ups(report)
    for key, rule in (("pass_lens", "Sl"), ("pass_patching", "Sx"), ("router_usage", "Sr")):
        row = rows[(key, rule)]
        assert row["route"] == "S" and set(row["statuses"]) == {OK}
        assert row["reading"]["route_fail"]["n_measured"] == row["reading"]["controls"]["n_measured"] == 6
    lens = rows[("pass_lens", "Sl")]["reading"]["route_fail"]["means"]
    assert {"pl_top1_flip_rate", "pl_gain_fewer", "pl_gain_more", "pl_kl_max"} <= set(lens)
    assert {"xp_effect", "xp_donor_flips"} <= set(rows[("pass_patching", "Sx")]["reading"]["route_fail"]["means"])
    assert {"ru_load_entropy", "ru_top_weight", "ru_pass_overlap"} <= set(
        rows[("router_usage", "Sr")]["reading"]["route_fail"]["means"])
    # the cards' readings are compared between the route's FAIL cases and their controls
    for key in ("pass_lens", "pass_patching", "router_usage"):
        outcomes = report["outcomes"]["S"][key]
        assert set(outcomes) == {m.field for m in CARDS[key]}
    assert report["outcomes"]["S"]["pass_lens"]["pl_kl_max"]["n"] == [6, 6]
    # the patch checked itself on every chunk, and the run left the pass count as it was
    assert report["checks"]["fidelity_states"]["pass_patching"] == ["passed"]
    assert model.loop_passes() == 3
    assert report["checks"]["only_rule_actions"] and report["checks"]["no_zero_for_failure"]
    assert report["rules_version"] == "rules-7"


@needs_inkling
def test_routes_u_and_s_share_the_white_box_pass_steps(tmp_path):
    model = _Scripted(INKLING_DEEP)
    report = _triage(tmp_path, model, _cases(("waver", "stuck")))
    routes = {tuple(r["routes"]) for r in report["cases"] if r["label"] == "fail"}
    assert routes == {("U",), ("S",)}
    states = {rule: (_layer(report, rule)["state"], _layer(report, rule)["via"])
              for rule in ("Ul", "Ux", "Sl", "Sx")}
    assert states == {"Ul": ("done", "pass_lens"), "Ux": ("done", "pass_patching"),
                      "Sl": ("done", "pass_lens"), "Sx": ("done", "pass_patching")}
    # no case is measured twice by one step: 6 FAIL cases a route, and the 6 PASS controls both
    # routes are matched with, which the second route reads from what the first one measured
    for key in ("pass_lens", "pass_patching"):
        assert report["checks"]["reused_chunks_disjoint"][key]
        assert sum(e["n_cases"] for e in report["executions"] if e["key"] == key) == 18
    # the routing layer belongs to route S alone
    assert _layer(report, "Sr")["state"] == "done"
    assert not any(x["rule_id"] == "Sr" for r in report["routes"] if r["route"] == "U" for x in r["layers"])


@needs_inkling
def test_where_the_run_has_no_pass_below_it_to_take_a_state_from_the_patch_uses_one_pass_more(tmp_path):
    """At 2 passes the donor with one pass fewer is a single pass: on this architecture it reads no
    messages, so its state has another shape. The gate says so before anything is spent."""
    model = _Scripted(INKLING_DEEP)
    with model.at_loop_passes(2):
        report = _triage(tmp_path, model)
        assert model.loop_passes() == 2
    state = _layer(report, "Sx")
    assert (state["state"], state["via"]) == ("done", "pass_patching_more")
    (tried,) = [t for t in state["tried"] if t["key"] == "pass_patching"]
    assert tried["status"] == "unsupported" and "reads no messages on this architecture" in tried["reason"]
    assert "pass_patching" not in {e["key"] for e in report["executions"]}
    assert set(_follow_ups(report)[("pass_patching_more", "Sx")]["statuses"]) == {OK}


@needs_inkling
def test_where_outputs_reason_before_they_answer_the_first_token_steps_are_not_run(tmp_path):
    model = _Scripted(INKLING_DEEP)
    report = _triage(tmp_path, model, answer_first=False)
    assert not set(PASS_KEYS) & {e["key"] for e in report["executions"] if e["status"] == OK}
    for rule in ("Sl", "Sx"):
        state = _layer(report, rule)
        assert state["state"] == "exhausted" and {t["status"] for t in state["tried"]} == {"not_applicable"}
    # the routers are read over the whole prompt, wherever the answer starts
    assert (_layer(report, "Sr")["state"], _layer(report, "Sr")["via"]) == ("done", "router_usage")
    # the two that rewrite the routing read the first generated token
    for rule in ("Sk", "Sw"):
        state = _layer(report, rule)
        assert state["state"] == "exhausted" and {t["status"] for t in state["tried"]} == {"not_applicable"}
    assert not {"expert_knockout", "routing_patching"} & {e["key"] for e in report["executions"]}


# -- a mixture of experts that does not loop: the routing layers alone ----------------------------


def test_a_mixture_of_experts_without_a_loop_gets_the_routing_layers_alone(tmp_path):
    model = _Scripted("qwen3_moe")
    assert Capability.ROUTING in model.capabilities and Capability.LOOP_PASSES not in model.capabilities
    layers = layers_for(model.capabilities)
    assert layers == with_routing_layers(LAYERS)
    report = _triage(tmp_path, model)
    assert (_layer(report, "Sr")["state"], _layer(report, "Sr")["via"]) == ("done", "router_usage")
    means = _follow_ups(report)[("router_usage", "Sr")]["reading"]["route_fail"]["means"]
    assert {"ru_load_entropy", "ru_top_weight"} <= set(means) and "ru_pass_overlap" not in means
    # a reading no case has is listed as not measured, never as a zero
    assert report["outcomes"]["S"]["router_usage"]["ru_pass_overlap"] == {"n": [0, 0], "observed": "not_measured"}
    assert not set(PASS_KEYS) & {e["key"] for e in report["executions"]}
    # the chosen experts are switched off and replaced for the answer position and the prompt
    assert (_layer(report, "Sk")["state"], _layer(report, "Sk")["via"]) == ("done", "expert_knockout")
    row = _follow_ups(report)[("expert_knockout", "Sk")]
    assert set(row["statuses"]) == {OK} and row["reading"]["route_fail"]["n_measured"] == 6
    assert {"ek_off_last", "ek_off_text", "ek_next_flips"} <= set(row["reading"]["route_fail"]["means"])
    outcomes = report["outcomes"]["S"]["expert_knockout"]
    assert set(outcomes) == {m.field for m in CARDS["expert_knockout"]}
    assert outcomes["ek_off_last"]["n"] == [6, 6]
    assert outcomes["ek_off_media"] == {"n": [0, 0], "observed": "not_measured"}     # text cases: no media group
    assert report["checks"]["fidelity_states"]["expert_knockout"] == ["passed"]
    # no case has media: exchanging the routing with a media-noised run is not run, and nothing is spent
    state = _layer(report, "Sw")
    assert state["state"] == "exhausted"
    (tried,) = state["tried"]
    assert (tried["key"], tried["status"]) == ("routing_patching", "unsupported")
    assert "no planned case fills" in tried["reason"]
    assert "routing_patching" not in {e["key"] for e in report["executions"]}


def test_stable_errors_on_media_get_their_routing_exchanged_with_the_noised_run(tmp_path):
    if not HAS_QWEN3_5_MOE:
        pytest.skip("transformers has no Qwen3.5-MoE class (needs >= 5)")
    model, cases = _Sees("qwen3_5_moe"), _image_cases()
    model.own = {c.inputs.prompt: c.inputs.image.tobytes() for c in cases}
    report = _triage(tmp_path, model, cases)
    assert {tuple(r["routes"]) for r in report["cases"] if r["label"] == "fail"} == {("S",)}
    assert [x["rule_id"] for r in report["routes"] if r["route"] == "S" for x in r["layers"]][-3:] == [
        "Sr", "Sk", "Sw"]
    rows = _follow_ups(report)
    for rule, key in (("Sr", "router_usage"), ("Sk", "expert_knockout"), ("Sw", "routing_patching")):
        assert (_layer(report, rule)["state"], _layer(report, rule)["via"]) == ("done", key)
        row = rows[(key, rule)]
        assert row["route"] == "S" and set(row["statuses"]) == {OK}
        assert row["reading"]["route_fail"]["n_measured"] == row["reading"]["controls"]["n_measured"] == 6
        assert set(report["outcomes"]["S"][key]) == {m.field for m in CARDS[key]}
    assert {"ek_off_last", "ek_off_media", "ek_off_text"} <= set(
        rows[("expert_knockout", "Sk")]["reading"]["route_fail"]["means"])
    assert {"rp_media_effect", "rp_overlap_media"} <= set(
        rows[("routing_patching", "Sw")]["reading"]["route_fail"]["means"])
    assert report["outcomes"]["S"]["routing_patching"]["rp_media_effect"]["n"] == [6, 6]
    # both wrote every router's own choice back on every chunk and got the run itself
    for key in ("expert_knockout", "routing_patching"):
        assert report["checks"]["fidelity_states"][key] == ["passed"]
    assert report["checks"]["only_rule_actions"] and report["checks"]["no_zero_for_failure"]


def test_routing_that_cannot_be_rewritten_is_refused_before_the_run():
    """A router that returns its scores only (Qwen3-MoE on transformers 4) leaves the choice to
    its layer: it can be read, not redirected."""
    model = TinyVLM("qwen3_moe")
    module = model._loaded[0]
    module.model.layers[1].mlp.gate = torch.nn.Linear(32, 8, bias=False)
    cases = _cases()
    for name in ("expert_knockout", "routing_patching"):
        assert "bare linear layer" in gate(registry.analyzers.get(name)(target="prediction"), model, cases)
    assert gate(registry.analyzers.get("router_usage")(n_shuffles=0), model, cases) is None
    assert model.n_forwards == 0


# -- the gate ------------------------------------------------------------------------------


def test_a_donor_pass_count_the_model_does_not_offer_is_refused_before_the_run():
    if not HAS_DORY:
        pytest.skip("transformers has no Dory class")
    model = TinyVLM("dory")
    fewer, more = (registry.analyzers.get("pass_patching")(donor=d) for d in ("fewer", "more"))
    cases = _cases()
    assert gate(fewer, model, cases) is None and gate(more, model, cases) is None
    before = model.n_forwards
    with model.at_loop_passes(min(model.loop_choices())):
        assert "is not among the model's" in gate(fewer, model, cases)
        assert gate(more, model, cases) is None
    with model.at_loop_passes(max(model.loop_choices())):
        assert "is not among the model's" in gate(more, model, cases)
        assert gate(fewer, model, cases) is None
    assert model.n_forwards == before      # read off the model's choices, no forward


@needs_inkling
def test_a_single_pass_donor_is_refused_before_the_run_where_passes_read_messages():
    model = TinyVLM(INKLING_DEEP)
    analyzer = registry.analyzers.get("pass_patching")
    cases = _cases()
    assert gate(analyzer(donor="fewer"), model, cases) is None      # 3 passes against 2
    assert "reads no messages on this architecture" in gate(analyzer(donor=1), model, cases)
    with model.at_loop_passes(2):
        assert "reads no messages on this architecture" in gate(analyzer(donor="fewer"), model, cases)
        assert gate(analyzer(donor="more"), model, cases) is None
    with model.at_loop_passes(1):
        assert "reads no messages on this architecture" in gate(analyzer(donor="more"), model, cases)
    assert model.n_forwards == 0 and model.loop_passes() == 3


def test_dory_takes_a_single_pass_as_donor_at_the_gate():
    if not HAS_DORY:
        pytest.skip("transformers has no Dory class")
    model = TinyVLM("dory")
    with model.at_loop_passes(2):
        assert gate(registry.analyzers.get("pass_patching")(donor="fewer"), model, _cases()) is None


# -- a larger sample runs the new cases alone -----------------------------------------------


def _rows(result):
    from evalrx.eval_agent.triage.actions import canonical

    return {str(r["sample_id"]): r for r in canonical(result.findings or {}).get("per_case") or []}


@needs_inkling
@pytest.mark.parametrize("name, config", [
    ("pass_lens", {"target": "prediction"}),
    ("pass_patching", {"donor": "fewer"}),
    ("pass_patching", {"donor": "more"}),
    ("router_usage", {"n_shuffles": 0}),
    ("expert_knockout", {"target": "prediction"}),
])
def test_the_new_reuse_steps_give_the_same_rows_whatever_shares_the_batch(name, config):
    model = TinyVLM(INKLING_DEEP)
    batch = CaseBatch([FailureCase(id=f"c{i}", inputs=Inputs(prompt=f"what is shown here {i}", image=image(i)),
                                   expected="x", label=Label.FAIL if i % 2 else Label.PASS) for i in range(5)])
    analyzer = registry.analyzers.get(name)(**config)
    whole = _rows(analyzer.run(model, batch))
    parts = {**_rows(analyzer.run(model, CaseBatch(list(batch)[:2]))),
             **_rows(analyzer.run(model, CaseBatch(list(batch)[2:])))}
    assert len(whole) == 5 and whole == parts
    assert {s.analyzer for s in candidate_steps((*LOOP_LAYERS, *ROUTING_LAYERS)) if s.reuse} == {
        "loop_contrast", "pass_lens", "pass_patching", *ROUTING_KEYS}


def test_the_noise_of_routing_patching_is_a_case_s_own_whatever_shares_the_batch():
    if not HAS_QWEN3_5_MOE:
        pytest.skip("transformers has no Qwen3.5-MoE class (needs >= 5)")
    model = TinyVLM("qwen3_5_moe")
    batch = CaseBatch([FailureCase(id=f"c{i}", inputs=Inputs(prompt=f"what is shown here {i}", image=image(i)),
                                   expected="x", label=Label.FAIL if i % 2 else Label.PASS) for i in range(5)])
    analyzer = registry.analyzers.get("routing_patching")(target="prediction")
    whole = _rows(analyzer.run(model, batch))
    parts = {**_rows(analyzer.run(model, CaseBatch(list(batch)[3:]))),
             **_rows(analyzer.run(model, CaseBatch(list(batch)[:3])))}
    assert len(whole) == 5 and whole == parts


# -- exploration: the steps that rewrite the routing stay on their own route ----------------------


def _wavering_image_cases() -> CaseBatch:
    """Six unstable errors, six stable ones and twelve right answers, every case with an image of its own."""
    done = {"finish_reason": "stop"}
    cases = []
    for i in range(6):
        for j, (kind, observed, label) in enumerate((("waver", "No", Label.FAIL), ("stuck", "No", Label.FAIL),
                                                     ("plain", "Yes", Label.PASS), ("plain-too", "Yes", Label.PASS))):
            cases.append(FailureCase(id=f"{kind}{i}", inputs=Inputs(prompt=f"Q{i} {kind}?", image=image(4 * i + j)),
                                     expected="Yes", observed=observed, label=label, metadata=dict(done)))
    return CaseBatch(cases)


def test_exploration_reads_the_routers_on_another_route_and_never_rewrites_them_there(tmp_path):
    """``Sk`` and ``Sw`` read drops of the answer margin, and the FAIL cases of another route have
    less margin to lose than a stable error's: exploration takes ``Sr`` outside route S, never them."""
    if not HAS_QWEN3_5_MOE:
        pytest.skip("transformers has no Qwen3.5-MoE class (needs >= 5)")
    assert [(x.rule_id, x.own_route_only) for x in ROUTING_LAYERS] == [("Sr", False), ("Sk", True), ("Sw", True)]
    assert not any(x.own_route_only for x in with_loop_layers(LAYERS))
    model, cases = _Sees("qwen3_5_moe"), _wavering_image_cases()
    model.own = {c.inputs.prompt: c.inputs.image.tobytes() for c in cases}
    ident = {"spec": model.spec.key, "arch": {"loop_passes": model.loop_passes()},
             "generation": {"max_new_tokens": 16}}
    report = run_triage(model, cases, out_dir=tmp_path, model_identity=ident, n_fail=12, task_kind="yes_no",
                        host_assumed_finish=True, scheduler="scored", explore_share=0.5,
                        layers=layers_for(model.capabilities), progress=None, max_actions=60,
                        analyzer_kwargs={"self_consistency": {"gen_kwargs": {"temperature": 1.0}}})
    assert {tuple(r["routes"]) for r in report["cases"] if r["label"] == "fail"} == {("U",), ("S",)}
    offered = {(t["route"], t["key"]) for d in [*report["decisions"], report["stop"]]
               for t in [*d.get("explore_targets", []), *d.get("explore_filtered", [])]}
    taken = {(d["route"], d["key"]) for d in report["decisions"] if d.get("choice") == "explore"}
    assert ("U", "router_usage") in offered | taken
    assert not {("U", "expert_knockout"), ("U", "routing_patching")} & (offered | taken)
    # on their own route the two are candidates like any other layer's
    for rule, key in (("Sk", "expert_knockout"), ("Sw", "routing_patching")):
        assert (_layer(report, rule)["state"], _layer(report, rule)["via"]) == ("done", key)
        assert {f["route"] for f in report["follow_ups"] if f["key"] == key} == {"S"}
