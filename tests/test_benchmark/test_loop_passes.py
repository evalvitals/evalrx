"""``--loop-passes``: the pass count of a looped model, from the CLI to the run's records.

A looped spec is reached by its registered key (the size matrix is the released
benchmark's and stays as specified). The same weights at another pass count are
another model under test: the count goes into the run directory, the baseline
file, the run log and the triage's model identity.
"""

from __future__ import annotations

import pytest

from evalrx.benchmark import runner
from evalrx.benchmark.models import SIZES, resolve
from evalrx.benchmark.run import build_parser
from evalrx.benchmark.tasks import get
from evalrx.core.capability import Capability
from evalrx.specs import get_spec
from tests.conftest import FakeModel, LoopedFakeModel
from tests.test_benchmark.test_runner_run import Cell

TASK = "bbh_causal_judgement"


def _load(*argv: str, model: str = "dory1.0-4b", backend: str = "hf_local"):
    args = build_parser().parse_args(["--modality", "llm", "--model", model, "--dataset", TASK,
                                      "--backend", backend, *argv])
    return runner.load_model(resolve(model, "llm", backend), args, get(TASK))


def test_a_looped_spec_runs_by_its_key_outside_the_size_matrix():
    for key in ("dory1.0-4b", "tml-d24-varloop", "inkling-2-mini"):
        assert key not in SIZES
        resolved = resolve(key, "llm", "hf_local")
        assert (resolved.spec_key, resolved.size, resolved.backend) == (key, None, "hf_local")
    assert resolve("tml-d24-varloop", "vlm", "hf_local").spec_key == "tml-d24-varloop"


def test_the_count_reaches_the_runtime_and_the_checkpoints_own_stands_without_the_flag():
    model, _gen, spec = _load("--loop-passes", "4")
    assert model.runtime.arch == {"loop_passes": 4} and spec.loop.choices == (1, 2, 3, 4)
    assert model._hf is None   # nothing loaded: the count was checked against the spec alone
    model, _gen, _spec = _load()
    assert model.runtime.arch == {}


@pytest.mark.parametrize("argv,model,backend,message", [
    (("--loop-passes", "9"), "dory1.0-4b", "hf_local", r"dory1.0-4b runs with \[1, 2, 3, 4\]"),
    (("--loop-passes", "2"), "inkling-2-mini", "hf_local", r"inkling-2-mini runs with \[3\]"),
    (("--loop-passes", "2"), "qwen3.5-2b", "hf_local", "qwen3.5-2b is not a looped model"),
    (("--loop-passes", "2", "--base-url", "http://localhost:1/v1"), "dory1.0-4b", "endpoint",
     "applied by --backend hf_local"),
])
def test_a_count_the_model_cannot_run_stops_the_run_before_anything_loads(argv, model, backend, message):
    with pytest.raises(SystemExit, match=message):
        _load(*argv, model=model, backend=backend)


def test_eager_attention_asks_for_the_capture_on_a_looped_spec_as_on_any_other():
    """A looped spec grants the capture capabilities; which white-box analyzers may read a
    looped stack is decided per analyzer (``Analyzer.execution_steps``)."""
    model, _gen, _spec = _load("--attn-impl", "eager", model="tml-d24-varloop")
    assert model.runtime.attn_impl == "eager" and Capability.ATTENTION in model.capabilities
    plain, _gen, _spec = _load("--attn-impl", "eager", model="qwen3.5-2b")
    assert Capability.ATTENTION in plain.capabilities


def test_enable_thinking_drops_the_answer_prefix_and_keeps_the_turn():
    _model, _gen, direct = _load(model="tml-d24-varloop")
    assert direct.answer_prefix == "<|message_model|><|content_text|>" and direct.turn is not None
    _model, _gen, thinking = _load("--enable-thinking", model="tml-d24-varloop")
    assert thinking.answer_prefix == "" and thinking.answer_stop == ()
    assert thinking.turn == direct.turn          # the answer is the last text message either way
    assert thinking.key == direct.key and thinking.loop == direct.loop


def test_the_run_directory_names_the_count_so_two_counts_never_share_one():
    def leaf(*argv):
        args = build_parser().parse_args(["--modality", "llm", "--model", "dory1.0-4b", "--run-dir", "runs", *argv])
        return runner.run_dir_for(args, get(TASK)).as_posix()

    assert leaf() == f"runs/dory1.0-4b/{TASK}"
    assert leaf("--loop-passes", "4") == f"runs/dory1.0-4b/{TASK}.p4"
    assert leaf("--loop-passes", "1", "--run-tag", "seed2") == f"runs/dory1.0-4b/{TASK}.p1.seed2"
    assert leaf("--run-tag", "seed2") == f"runs/dory1.0-4b/{TASK}.seed2"


def test_arch_state_reads_the_count_the_loaded_model_runs_with():
    looped = LoopedFakeModel(lambda prompt, passes: "A", passes=2)
    assert runner._arch_state(looped, get_spec("dory1.0-4b")) == {"loop_passes": 2}
    # a spec without a loop block adds nothing, so earlier records and identities are unchanged
    assert runner._arch_state(FakeModel(), get_spec("qwen3.5-2b")) == {}
    # a backend that cannot tell (an endpoint) records that it does not know
    assert runner._arch_state(FakeModel(), get_spec("dory1.0-4b")) == {"loop_passes": None}


@pytest.fixture
def cell(monkeypatch, tmp_path):
    return Cell(monkeypatch, tmp_path)


def test_the_baseline_and_the_run_log_record_the_count(cell):
    looped = LoopedFakeModel(lambda prompt, passes: "A", passes=4)
    assert cell.run("--loop-passes", "4", "--skip-fix", model="dory1.0-4b", backend="hf_local",
                    model_obj=looped) == 0
    assert cell.run_dir.name == f"{TASK}.p4"
    assert cell.read("baseline.json")["loop_passes"] == 4
    assert cell.config()["loop_passes"] == 4


def test_a_model_that_is_not_looped_records_no_count(cell):
    assert cell.run("--baseline-only") == 0
    assert "loop_passes" not in cell.read("baseline.json")


def test_the_triage_gets_the_count_in_its_identity_and_the_loop_layer_in_its_rules(cell, monkeypatch):
    import evalrx.eval_agent.triage as triage
    from evalrx.eval_agent.triage.rules import LAYERS, with_loop_layers

    seen: dict = {}

    def run_triage(model, explore, **kwargs):
        seen.update(kwargs)
        return {"summary": {}, "executions": [], "stop": {"reason": "no_candidate"}, "scheduler": "scored",
                "code": {"tree": "x"}}

    monkeypatch.setattr(triage, "run_triage", run_triage)
    looped = LoopedFakeModel(lambda prompt, passes: "A", passes=1)
    assert cell.run("--m1-policy", "triage_active", "--loop-passes", "1", model="dory1.0-4b", backend="hf_local",
                    model_obj=looped) == 0
    assert seen["model_identity"]["arch"] == {"loop_passes": 1}
    assert seen["layers"] == with_loop_layers(LAYERS)
    assert set(seen["analyzer_kwargs"]["loop_contrast"]) == {"score_fn"}

    # every other model: the rules as they are, and an identity without the key
    seen.clear()
    assert cell.run("--m1-policy", "triage_active") == 0
    assert "arch" not in seen["model_identity"] and seen["layers"] == LAYERS
    assert "loop_contrast" not in seen["analyzer_kwargs"]


def test_a_looped_mixture_of_experts_also_gets_the_routing_layers(cell, monkeypatch):
    import evalrx.eval_agent.triage as triage
    from evalrx.core.capability import Capability
    from evalrx.eval_agent.triage.rules import LAYERS, with_loop_layers, with_routing_layers

    seen: dict = {}

    def run_triage(model, explore, **kwargs):
        seen.update(kwargs)
        return {"summary": {}, "executions": [], "stop": {"reason": "no_candidate"}, "scheduler": "scored",
                "code": {"tree": "x"}}

    monkeypatch.setattr(triage, "run_triage", run_triage)
    looped = LoopedFakeModel(lambda prompt, passes: "A", passes=3,
                             capabilities={Capability.GENERATE, Capability.LOOP_PASSES, Capability.ROUTING})
    assert cell.run("--m1-policy", "triage_active", "--loop-passes", "3", model="dory1.0-4b", backend="hf_local",
                    model_obj=looped) == 0
    assert seen["layers"] == with_routing_layers(with_loop_layers(LAYERS))
    assert [x.rule_id for x in seen["layers"] if x.route == "S"][-5:] == ["Sl", "Sx", "Sr", "Sk", "Sw"]


# ----------------------------------------------------------------------
# The protocol says what the model's architecture is
# ----------------------------------------------------------------------

def _tiny_spec(family: str, *, moe: bool):
    from types import SimpleNamespace

    from tests import tiny_whitebox as tw

    return SimpleNamespace(key=f"tiny-{family}", loop=tw.LOOPS.get(family), is_moe=moe,
                           module_paths=SimpleNamespace(router="mlp.gate" if moe else None))


def test_the_protocol_of_a_looped_mixture_of_experts_run_states_the_block_the_count_and_the_experts():
    tw = pytest.importorskip("tests.tiny_whitebox")
    if not tw.HAS_INKLING_LOOP:
        pytest.skip("needs transformers with Inkling 2 loop")
    model = tw.TinyVLM("inkling2_loop")
    spec = _tiny_spec("inkling2_loop", moe=True)
    facts = runner._arch_facts(model, spec)
    assert facts == {"loop": {"passes": 3, "choices": [1, 2, 3, 4, 5], "first_layer": 2, "last_layer": 3,
                              "n_layers": 6, "n_steps": 10},
                     "routing": {"router_layers": 6, "n_layers": 6, "n_experts": 8, "top_k": 2}}
    plain = get(TASK).protocol("tiny")
    protocol = runner.with_architecture(plain, model, spec)
    assert protocol.description == plain.description + (
        " The model is a looped transformer: layers 2 to 3 (counted from 0) of its 6 decoder layers form one "
        "block that runs 3 times per token in this run (10 layer executions per forward); the checkpoint can "
        "run the block 1, 2, 3, 4 or 5 times. The model is a mixture-of-experts model: in each of its 6 "
        "decoder layers a router sends every token to 2 of 8 experts.")
    assert protocol.metadata["architecture"] == facts and "architecture" not in plain.metadata
    assert (protocol.task_domain, protocol.success_criteria) == (plain.task_domain, plain.success_criteria)
    with model.at_loop_passes(2):   # the count is the run's, read when the protocol is made
        assert runner._arch_facts(model, spec)["loop"]["passes"] == 2
        assert "runs 2 times per token in this run (8 layer executions" in runner._arch_note(
            runner._arch_facts(model, spec))


def test_the_protocol_of_a_routed_model_without_a_loop_states_the_experts_only():
    tw = pytest.importorskip("tests.tiny_whitebox")
    model = tw.TinyVLM("qwen3_moe")
    facts = runner._arch_facts(model, _tiny_spec("qwen3_moe", moe=True))
    assert facts == {"routing": {"router_layers": 6, "n_layers": 6, "n_experts": 8, "top_k": 2}}
    assert runner._arch_note(facts) == ("The model is a mixture-of-experts model: in each of its 6 decoder "
                                        "layers a router sends every token to 2 of 8 experts.")


def test_a_plain_dense_model_keeps_its_protocol_as_the_task_wrote_it():
    tw = pytest.importorskip("tests.tiny_whitebox")
    plain = get(TASK).protocol("tiny")
    assert runner.with_architecture(plain, tw.TinyVLM("qwen2_5_vl"), _tiny_spec("qwen2_5_vl", moe=False)) is plain
    assert runner._arch_note({}) == ""


def test_a_served_or_fixed_count_model_gets_only_what_can_be_known_without_its_module():
    served = FakeModel(capabilities={Capability.GENERATE})   # no torch module behind it
    facts = runner._arch_facts(served, get_spec("inkling-2-mini"))
    assert facts == {"loop": {"passes": None, "choices": [3]}, "routing": {}}
    assert runner._arch_note(facts) == (
        "The model is a looped transformer: one block of its decoder layers runs several times per token; "
        "the number of passes is fixed. The model is a mixture-of-experts model: its layers send every token "
        "to a few experts chosen by a router.")
    looped = LoopedFakeModel(lambda prompt, passes: "A", passes=2)
    note = runner._arch_note(runner._arch_facts(looped, get_spec("dory1.0-4b")))
    assert note == ("The model is a looped transformer: one block of its decoder layers runs 2 times per "
                    "token in this run; the checkpoint can run the block 1, 2, 3 or 4 times.")
