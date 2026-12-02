"""``pass_patching``: which positions carry the difference a pass count makes.

The donor is the same input at another pass count; the state entering its last pass is
written into the run's own last pass. Pinned on the tiny real looped stacks of
``tests/tiny_whitebox.py``:

* with every position in the donor's state the run computes what the donor computed
  (the check the analyzer makes itself, and raises on);
* the effect and the group shares against an independent measurement;
* which donors an architecture allows;
* the pass count the model had before is the one it has after;
* who is offered the analyzer.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from evalrx.analyzers._internals.access import decoder_stack  # noqa: E402
from evalrx.analyzers._internals.attn_tap import FidelityError  # noqa: E402
from evalrx.analyzers._internals.residual import residual_hooks  # noqa: E402
from evalrx.analyzers._internals.targets import build_margin  # noqa: E402
from evalrx.analyzers.patching.pass_patching import PassPatchingAnalyzer  # noqa: E402
from evalrx.core.capability import Capability, CapabilityError  # noqa: E402
from evalrx.core.case import CaseBatch, FailureCase, Inputs, Label  # noqa: E402
from evalrx.core.registry import registry  # noqa: E402
from tests.tiny_whitebox import HAS_INKLING_LOOP, INKLING_DEEP, LOOPED_FAMILIES, TinyVLM, image  # noqa: E402

pytestmark = pytest.mark.skipif(not LOOPED_FAMILIES, reason="transformers has no looped model class (needs >= 5.24)")

FAMILIES = LOOPED_FAMILIES + ((INKLING_DEEP,) if HAS_INKLING_LOOP else ())


@pytest.fixture(scope="module", params=FAMILIES)
def looped(request):
    return TinyVLM(request.param)


@pytest.fixture(scope="module")
def inkling():
    if not HAS_INKLING_LOOP:
        pytest.skip("transformers has no Inkling 2 loop class")
    return TinyVLM(INKLING_DEEP)      # its passes differ far more than the tiny Dory's


def _batch(n: int = 4, with_image: bool = True) -> CaseBatch:
    return CaseBatch([FailureCase(id=f"c{i}", inputs=Inputs(prompt=f"what is shown here {i}",
                                                           image=image(i) if with_image else None),
                                  expected="x", label=Label.FAIL if i % 2 else Label.PASS) for i in range(n)])


def _last(model, inputs, **hooks):
    with torch.no_grad(), residual_hooks(model, **hooks) as session:
        trace = model.forward(inputs, capture={Capability.LOGITS})
    return trace.require(Capability.LOGITS)[-1:].float(), session.captured, trace


@pytest.mark.parametrize("donor", ["fewer", "more"])
def test_every_position_in_the_donors_state_is_the_donors_run(looped, donor):
    findings = PassPatchingAnalyzer(donor=donor, n_points=2, min_effect=1e-6).run(looped, _batch()).findings
    assert findings["base_passes"] == 3 and findings["donor_passes"] == (2 if donor == "fewer" else 4)
    assert findings["patch_fidelity"]["faithful"] and findings["patch_fidelity"]["max_diff"] == 0.0
    plan = decoder_stack(looped._hf[0]).plan
    last_layer = plan.loop_end - 1
    assert findings["sites"] == [f"L{plan.loop_start}@3", f"L{last_layer}@3"]
    other = findings["donor_passes"]
    assert findings["donor_sites"] == [f"L{plan.loop_start}@{other}", f"L{last_layer}@{other}"]
    assert findings["n_cases_analyzed"] == 4 and looped.loop_passes() == 3


def test_the_shares_are_the_margin_moved_by_one_groups_state(inkling):
    batch = _batch()
    findings = PassPatchingAnalyzer(min_effect=0.01).run(inkling, batch).findings
    module = inkling._hf[0]
    plan = decoder_stack(module).plan
    entry = plan.step_of(plan.loop_start, 2)
    assert findings["sites"] == ["L2@3"] and findings["media_slot"] == "image"
    traced = 0
    for case, row in zip(batch, findings["per_case"]):
        logits, _, trace = _last(inkling, case.inputs)
        margin, _ = build_margin("prediction", logits, model=inkling, case=case)
        with inkling.at_loop_passes(2):
            source = decoder_stack(module).plan.step_of(plan.loop_start, 1)
            donor_logits, donor, _ = _last(inkling, case.inputs, capture={source: None}, carried=True)
        m_run, m_donor = margin.value(logits), margin.value(donor_logits)
        assert row["sample_id"] == case.id
        assert row["xp_margin_run"] == pytest.approx(m_run, abs=1e-4)
        assert row["xp_effect"] == pytest.approx(m_run - m_donor, abs=1e-4)
        assert row["xp_donor_flips"] == (int(donor_logits[-1].argmax()) != int(logits[-1].argmax()))
        assert row["xp_effect_traceable"] == (abs(m_run - m_donor) >= 0.01)
        if not row["xp_effect_traceable"]:
            continue
        traced += 1
        media = list(trace.token_type_map.image_pos)
        last = trace.seq_len - 1
        groups = {"last": [last], "media": media,
                  "text": [p for p in range(trace.seq_len) if p not in media and p != last]}
        for name, positions in groups.items():
            patched, _, _ = _last(inkling, case.inputs, replace={entry: (positions, donor[source][positions])})
            share = (m_run - margin.value(patched)) / (m_run - m_donor)
            assert row[f"xp_share_{name}"] == pytest.approx(share, abs=2e-4), (case.id, name)
    assert traced >= 2 and findings["n_traced"] == traced
    assert findings["frac_traceable"] == traced / 4
    assert set(findings["mean_share_curves"]) == {"last", "media", "text"}
    assert set(findings["mean_share_by_group"]) <= {"fail", "pass"}
    # a donor that answers differently is counted, with the first group that alone brings its answer
    flips = [r for r in findings["per_case"] if r["xp_donor_flips"]]
    assert findings["frac_donor_flips"] == len(flips) / 4
    assert sum(findings["flip_group_counts"].values()) == len(flips)
    assert all(r.get("xp_flip_group", "last") in ("last", "media", "text") for r in flips)


def test_a_text_only_input_has_no_media_group(inkling):
    findings = PassPatchingAnalyzer(min_effect=0.01).run(inkling, _batch(with_image=False)).findings
    assert findings["media_slot"] is None
    assert all("xp_share_media" not in row for row in findings["per_case"])
    assert "media" not in findings["mean_share_curves"]


def test_a_case_the_pass_count_barely_moves_reports_the_effect_only(looped):
    findings = PassPatchingAnalyzer(min_effect=1e9).run(looped, _batch(2)).findings
    assert findings["n_traced"] == 0 and findings["frac_traceable"] == 0.0
    for row in findings["per_case"]:
        assert row["xp_effect_traceable"] is False and not any(k.startswith("xp_share_") for k in row)
    assert findings["patch_fidelity"]["faithful"]            # the check is still made


def test_the_donor_has_to_be_another_count_the_model_offers(looped):
    with pytest.raises(ValueError, match="donor must be one of"):
        PassPatchingAnalyzer(donor="other")
    with pytest.raises(ValueError, match="n_points must be >= 1"):
        PassPatchingAnalyzer(n_points=0)
    with pytest.raises(ValueError, match="is the run's own"):
        PassPatchingAnalyzer(donor=3).run(looped, _batch(1))
    with pytest.raises(ValueError, match=r"donor pass count 9 .* is not among"):
        PassPatchingAnalyzer(donor=9).run(looped, _batch(1))
    top = max(looped.loop_choices())
    with looped.at_loop_passes(top), pytest.raises(ValueError, match="is not among"):
        PassPatchingAnalyzer(donor="more").run(looped, _batch(1))
    assert looped.loop_passes() == 3


def test_a_single_pass_cannot_stand_in_where_messages_are_read(inkling):
    """The first pass of the Inkling 2 loop reads no messages, so its state has no memory part."""
    with pytest.raises(ValueError, match="reads no messages on this architecture"):
        PassPatchingAnalyzer(donor=1).run(inkling, _batch(1))
    with inkling.at_loop_passes(1), pytest.raises(ValueError, match="reads no messages on this architecture"):
        PassPatchingAnalyzer(donor=2).run(inkling, _batch(1))
    assert inkling.loop_passes() == 3


def test_dory_takes_a_single_pass_as_donor():
    if "dory" not in LOOPED_FAMILIES:
        pytest.skip("transformers has no Dory class")
    findings = PassPatchingAnalyzer(donor=1, min_effect=1e-6).run(TinyVLM("dory"), _batch(2)).findings
    assert findings["donor_sites"] == ["L2@1"] and findings["patch_fidelity"]["max_diff"] == 0.0


def test_a_patch_that_does_not_reach_the_last_pass_is_caught(inkling, monkeypatch):
    """Without the write the "patched" run is the run itself, which is not the donor's."""
    from contextlib import contextmanager

    import evalrx.analyzers._internals.residual as residual

    real = residual.residual_hooks

    @contextmanager
    def without_writes(model, **kwargs):
        kwargs.pop("replace", None)
        with real(model, **kwargs) as session:
            yield session

    monkeypatch.setattr(residual, "residual_hooks", without_writes)
    with pytest.raises(FidelityError, match="differ from the donor's") as caught:
        PassPatchingAnalyzer().run(inkling, _batch(1))
    assert caught.value.verdict["faithful"] is False and caught.value.verdict["max_diff"] > 0.1
    assert inkling.loop_passes() == 3


def test_only_a_looped_model_is_offered_it(looped):
    assert "pass_patching" in registry.analyzers.names_compatible_with(looped)
    plain = TinyVLM("qwen2_5_vl")
    assert "pass_patching" not in registry.analyzers.names_compatible_with(plain)
    with pytest.raises(CapabilityError):
        PassPatchingAnalyzer().run(plain, _batch(1))
