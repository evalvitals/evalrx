"""``pass_lens``: the answer position's next-token distribution at every pass count.

Pinned here, on the tiny real looped stacks of ``tests/tiny_whitebox.py``:

* the premise the reading rests on: the state a run at ``k`` passes leaves its looped
  block with is the state after pass ``k`` of a longer run, so reading at ``k`` passes
  is reading the run's own pass ``k`` through the output section;
* the readings against an independent measurement, with the target fixed at the run's
  own count;
* the pass count the model had before is the one it has after, also when a forward fails;
* who is offered the analyzer.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from evalrx.analyzers.lens.pass_lens import PassLensAnalyzer  # noqa: E402
from evalrx.core.capability import Capability, CapabilityError  # noqa: E402
from evalrx.core.case import CaseBatch, FailureCase, Inputs, Label  # noqa: E402
from evalrx.core.registry import registry  # noqa: E402
from tests.tiny_whitebox import LOOPED_FAMILIES, TinyVLM, image  # noqa: E402

pytestmark = pytest.mark.skipif(not LOOPED_FAMILIES, reason="transformers has no looped model class (needs >= 5.24)")


@pytest.fixture(scope="module", params=LOOPED_FAMILIES)
def looped(request):
    return TinyVLM(request.param)


@pytest.fixture(scope="module")
def inkling():
    if "inkling2_loop" not in LOOPED_FAMILIES:
        pytest.skip("transformers has no Inkling 2 loop class")
    return TinyVLM("inkling2_loop")   # its passes differ far more than the tiny Dory's


def _batch(n: int = 4, gold: "str | None" = "x") -> CaseBatch:
    return CaseBatch([FailureCase(id=f"c{i}", inputs=Inputs(prompt=f"what is shown here {i}", image=image(i)),
                                  expected=gold, label=Label.FAIL if i % 2 else Label.PASS) for i in range(n)])


def _row(model, inputs, passes):
    with model.at_loop_passes(passes):
        return model.forward(inputs, capture={Capability.LOGITS}).require(Capability.LOGITS)[-1].double()


def test_the_state_after_pass_k_is_the_same_in_a_longer_run(looped):
    """What makes a k-pass run "the run's own pass k, decoded by the output section"."""
    inputs = _batch(1)[0].inputs
    longest = max(looped.loop_choices())
    with looped.at_loop_passes(longest):
        long = looped.forward(inputs, capture={Capability.HIDDEN_STATES})
    moved = []
    for k in looped.loop_choices():
        with looped.at_loop_passes(k):
            short = looped.forward(inputs, capture={Capability.HIDDEN_STATES})
        plan = short.extras["execution"]
        width = plan["loop_end"] - plan["loop_start"]
        end = plan["loop_start"] + k * width           # hidden_states[0] is the embedding output
        for index in range(end + 1):
            assert torch.equal(long.hidden_states[index], short.hidden_states[index]), (k, index)
        moved.append(float((long.hidden_states[end] - long.hidden_states[plan["loop_start"] + width]).abs().max()))
    assert moved[0] == 0.0 and min(moved[1:]) > 0     # and the passes are not copies of the first


def test_the_readings_are_the_models_own_distribution_at_each_count(inkling):
    batch = _batch()
    findings = PassLensAnalyzer().run(inkling, batch).findings
    assert findings["base_passes"] == 3 and findings["passes"] == {f"p{k}": k for k in (1, 2, 3, 4, 5)}
    assert findings["n_cases_analyzed"] == 4 and findings["n_skipped"] == 0 and findings["target"] == "prediction"
    # the target is the token the run's own count ranks first
    assert findings["frac_ranks_first_by_pass"]["p3"] == 1.0
    for case, row in zip(batch, findings["per_case"]):
        rows = {k: _row(inkling, case.inputs, k) for k in (1, 2, 3, 4, 5)}
        target = int(rows[3].argmax())
        probs = {k: float(torch.softmax(rows[k], -1)[target]) for k in rows}
        assert row["sample_id"] == case.id
        for k in rows:
            # the reading sums the target's surface forms, so it is at least the token's own probability
            assert row[f"pl_prob_p{k}"] >= round(probs[k], 4) - 1e-4
        assert row["pl_prob_base"] == row["pl_prob_p3"]
        first = [k for k in rows if int(rows[k].argmax()) == target]
        assert row["pl_formed_pass"] <= first[0]
        log_p = {k: torch.log_softmax(rows[k], -1) for k in rows}
        kl = max(float((log_p[3].exp() * (log_p[3] - log_p[k])).sum()) for k in (1, 2, 4, 5))
        assert row["pl_kl_max"] == pytest.approx(kl, abs=1e-3)
        assert row["pl_gain_fewer"] == pytest.approx(
            max(row["pl_prob_p1"], row["pl_prob_p2"]) - row["pl_prob_p3"], abs=2.1e-4)   # each side is rounded
        assert row["pl_gain_more"] == pytest.approx(
            max(row["pl_prob_p4"], row["pl_prob_p5"]) - row["pl_prob_p3"], abs=2.1e-4)
        assert 0.0 <= row["pl_top1_flip_rate"] <= 1.0
    # on this model the pass count moves the first-ranked token
    assert findings["mean_top1_flip_rate"] > 0
    assert set(findings["mean_p_target_by_pass"]) == {"fail", "pass"}


def test_settled_is_the_start_of_the_last_run_of_counts_that_rank_the_target_first(inkling, monkeypatch):
    """Scripted logits: the target ranks first at 2, not at 3 (the run's count is 4), then at 4 and 5."""
    from evalrx.core.model import Trace

    winners = {1: 5, 2: 7, 3: 5, 4: 7, 5: 7}

    def forward(inputs, capture, spec=None):
        logits = torch.zeros(3, 16)
        logits[-1, winners[inkling.loop_passes()]] = 4.0
        logits[-1, 9] = 1.0
        return Trace(tokens=["a", "b", "c"], token_ids=[1, 2, 3], provided={Capability.LOGITS}, logits=logits)

    monkeypatch.setattr(inkling, "forward", forward)
    with inkling.at_loop_passes(4):
        row = PassLensAnalyzer().run(inkling, _batch(1)).findings["per_case"][0]
    assert row["pl_formed_pass"] == 2 and row["pl_settled_pass"] == 4
    assert row["pl_top1_flip_rate"] == pytest.approx(0.5)   # counts 1 and 3 of the four others
    assert row["pl_gain_fewer"] < 0.01 and row["pl_gain_more"] == pytest.approx(0.0, abs=1e-4)
    # the target ranks first at no later count than 3: not settled
    winners[5] = 5
    with inkling.at_loop_passes(4):
        row = PassLensAnalyzer().run(inkling, _batch(1)).findings["per_case"][0]
    assert "pl_settled_pass" not in row and row["pl_formed_pass"] == 2


def test_the_gold_target_and_the_counts_can_be_chosen(inkling):
    findings = PassLensAnalyzer(target="gold", passes=(1, 5)).run(inkling, _batch()).findings
    assert findings["passes"] == {"p1": 1, "p3": 3, "p5": 5} and findings["target"] == "gold"
    row = findings["per_case"][0]
    assert {"pl_prob_p1", "pl_prob_p3", "pl_prob_p5"} <= set(row) and "pl_prob_p2" not in row
    # a case without a gold answer is counted, not guessed
    mixed = CaseBatch(list(_batch(2)) + [FailureCase(id="nogold", inputs=Inputs(prompt="what"), label=Label.FAIL)])
    findings = PassLensAnalyzer(target="gold").run(inkling, mixed).findings
    assert findings["n_cases_analyzed"] == 2 and findings["skip_reasons"] == {"no_gold": 1}
    with pytest.raises(ValueError, match="no case could be analysed"):
        PassLensAnalyzer(target="gold").run(inkling, _batch(2, gold=None))


def test_bad_settings_are_refused(inkling):
    with pytest.raises(ValueError, match="target must be one of"):
        PassLensAnalyzer(target="answer")
    with pytest.raises(ValueError, match=r"pass counts \[9\] are not among"):
        PassLensAnalyzer(passes=(2, 9)).run(inkling, _batch(1))
    with pytest.raises(ValueError, match="no pass count to compare"):
        PassLensAnalyzer(passes=(3,)).run(inkling, _batch(1))


def test_the_pass_count_is_restored(looped, monkeypatch):
    before = looped.loop_passes()
    PassLensAnalyzer().run(looped, _batch(2))
    assert looped.loop_passes() == before
    real, calls = looped.forward, []

    def failing(inputs, capture, spec=None):
        calls.append(looped.loop_passes())
        if len(calls) == 3:
            raise RuntimeError("boom")
        return real(inputs, capture, spec)

    monkeypatch.setattr(looped, "forward", failing)
    with pytest.raises(RuntimeError, match="boom"):
        PassLensAnalyzer().run(looped, _batch(2))
    assert looped.loop_passes() == before and calls[0] == before


def test_only_a_looped_model_with_a_pass_count_to_set_is_offered_it(looped):
    assert "pass_lens" in registry.analyzers.names_compatible_with(looped)
    plain = TinyVLM("qwen2_5_vl")
    assert "pass_lens" not in registry.analyzers.names_compatible_with(plain)
    with pytest.raises(CapabilityError):
        PassLensAnalyzer().run(plain, _batch(1))
