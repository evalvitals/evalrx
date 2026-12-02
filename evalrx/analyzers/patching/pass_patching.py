"""Pass patching — which positions carry the difference a pass over the looped block makes?

``loop_contrast`` and ``pass_lens`` run a looped model at another pass count and
see the answer move. This analyzer asks where in the sequence that difference
sits. The donor is the same input run at another pass count. The state entering
the donor's LAST pass is written into the run's own last pass, for one group of
positions at a time, and the answer margin is read again:

* ``all``   — every position. The run's last pass then starts from exactly what
  the donor's last pass started from, so it computes what the donor computed:
  the patched logits must equal the donor's. This is the check
  (``patch_fidelity``); a run that fails it raises
  :class:`~evalrx.analyzers._internals.attn_tap.FidelityError`.
* ``last``  — the final prompt position, where the answer is read out;
* ``media`` — the image / audio tokens, when the input has any;
* ``text``  — the other prompt positions.

``follow share(g) = (m_run − m_patched(g)) / (m_run − m_donor)`` on the
next-token margin of the run's own answer
(:mod:`evalrx.analyzers._internals.targets`): 1 = setting this group alone to
the donor's state moves the answer as far as the whole other pass count does,
0 = the group does not carry the difference. The shares of the groups need not
add up to 1: the last pass lets the positions read each other. When the two
counts barely differ on a case (``|m_run − m_donor| < min_effect``) there is
nothing to place, and the case reports the effect only.

With ``donor="fewer"`` (the default: one pass fewer) the question is what the
pass before the last added, and where; with ``"more"`` where one more pass would
act. ``n_points > 1`` repeats the patch at layers further into the last pass
(same layer of the donor's last pass): the group shares then trace how the
difference moves towards the answer position inside the pass.

What the "state entering the last pass" is depends on the architecture
(:mod:`evalrx.analyzers._internals.carried`). On Dory it is the hidden state. On
the Inkling 2 loop every pass starts again from the state before the block and
differs only in the messages it reads from the previous pass, so the state also
holds what the previous pass left for them; a pass without a previous one has
none, and neither the run nor the donor can then be a single pass.

That the donor's state is the run's own state one pass earlier (or later) is
the property ``pass_lens`` rests on: a pass does not know how many follow it.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

from evalrx.core.analyzer import Analyzer
from evalrx.core.capability import Capability
from evalrx.core.registry import register_analyzer
from evalrx.core.result import Result

if TYPE_CHECKING:
    from evalrx.core.case import CaseBatch
    from evalrx.core.model import Model

DONORS = ("fewer", "more")
GROUPS = ("last", "media", "text")


@register_analyzer("pass_patching")
class PassPatchingAnalyzer(Analyzer):
    """Write another pass count's state into the run's last pass, one group of positions at a time.

    Hyper-parameters:
        donor:      ``"fewer"`` (default: one pass fewer than the run), ``"more"`` (one
                    more), or a pass count the model offers.
        n_points:   layers of the looped block at which the patch is made, spread evenly
                    from its first; 1 (default) = the entry of the last pass only.
        min_effect: smallest ``|m_run − m_donor|`` (logits) worth placing; the shares are
                    divided by it (see ``causal_trace`` on bf16 logits).
        max_cases:  label-stratified cap; 0 (the default) = every case. Cost per case:
                    2 + ``n_points`` × (groups + 1) logits-only forwards.
    """

    name = "pass_patching"
    description = (
        "Looped models only. Writes the state entering the last pass of a run at another pass "
        "count into the run's own last pass, for the answer position, the media tokens and the "
        "other prompt tokens in turn: which positions carry the difference the pass count makes "
        "to the answer."
    )
    requires = frozenset({Capability.HIDDEN_STATES, Capability.LOGITS, Capability.LOOP_PASSES})
    #: sites are layer executions of the last pass
    execution_steps = True
    writes_residual = True
    applies_to_modalities = frozenset({"text", "image", "audio", "video"})
    signal_docs = {
        "xp_margin_run": ("Answer margin, run's own pass count", "Logit margin of the answer the run gives, at the "
                          "pass count the run uses."),
        "xp_effect": ("Margin change at the other pass count", "The run's margin minus the margin of the same answer "
                      "at the donor pass count. Positive means the run's count favours its answer more than the "
                      "donor's count does."),
        "xp_effect_traceable": ("Pass-count effect traceable", "The two pass counts differ on the margin by at least "
                                "min_effect, so the difference could be placed on positions."),
        "xp_donor_flips": ("Other pass count answers differently", "The donor pass count ranks a different token "
                           "first than the run does."),
        "xp_share_last": ("Share carried by the answer position", "Share of the pass-count effect that appears when "
                          "only the final prompt position enters the last pass in the donor's state."),
        "xp_share_media": ("Share carried by the media tokens", "The same for the image / audio tokens alone."),
        "xp_share_text": ("Share carried by the other prompt tokens", "The same for the prompt positions that are "
                          "neither media nor the last."),
        "xp_flip_group": ("Group that brings the other answer", "Where the donor answers differently: the first of "
                          "last / media / text whose state alone makes the run rank the donor's token first. "
                          "Missing when no single group does."),
    }

    donor: "str | int"
    n_points: int
    min_effect: float
    max_cases: int

    def __init__(self, donor: "str | int" = "fewer", n_points: int = 1, min_effect: float = 1.0,
                 max_cases: int = 0) -> None:
        if not (donor in DONORS or (isinstance(donor, int) and not isinstance(donor, bool))):
            raise ValueError(f"donor must be one of {DONORS} or a pass count, got {donor!r}")
        if n_points < 1:
            raise ValueError(f"n_points must be >= 1, got {n_points}")
        super().__init__(donor=donor, n_points=n_points, min_effect=min_effect, max_cases=max_cases)

    def _donor_count(self, base: int, choices: "tuple[int, ...]") -> int:
        other = base - 1 if self.donor == "fewer" else base + 1 if self.donor == "more" else int(self.donor)
        if other == base:
            raise ValueError(f"{self.name}: the donor pass count is the run's own ({base})")
        if other not in choices:
            raise ValueError(f"{self.name}: donor pass count {other} (donor={self.donor!r}, the run uses {base}) "
                             f"is not among the model's {list(choices)}")
        return other

    def config_gap(self, model: "Model") -> "str | None":
        """Why the donor pass count cannot be used on *model*: it is not one the model offers,
        or the architecture gives the state entering its last pass another shape."""
        base = model.loop_passes()
        if base is None:
            return f"{model!r} reports no pass count (loop_passes() is None)"
        try:
            other = self._donor_count(int(base), tuple(model.loop_choices()))
        except ValueError as exc:
            return str(exc)
        if getattr(model, "_hf", True) is None:     # weights not loaded: asking must not load them
            return None
        return self._memory_gap(model, int(base), other)

    def _memory_gap(self, model: "Model", base: int, other: int) -> "str | None":
        """On a stack whose passes read messages from the previous pass (the Inkling 2 loop), a
        first pass reads none: its state lacks that part and cannot stand in for a later
        pass's, or take one. Read off the stack's layout, without a forward; ``None`` for a
        model whose module cannot be inspected (the run itself then compares the shapes)."""
        from evalrx.analyzers._internals.access import decoder_stack, torch_module
        from evalrx.analyzers._internals.carried import carried_state

        try:
            module = torch_module(model, self.name)
        except Exception:  # noqa: BLE001 - no local module to inspect
            return None

        def memory(passes: int) -> "int | None":
            stack = decoder_stack(module)
            carry = carried_state(stack)[0]
            if carry is None or not stack.plan.looped:
                return None
            return carry.n_memory[stack.plan.step_of(stack.plan.loop_start, passes - 1)]

        own = memory(base)
        with model.at_loop_passes(other):
            theirs = memory(other)
        if own == theirs:
            return None
        return (f"{self.name}: the state entering the last pass holds {own} parts of the previous pass at "
                f"{base} passes and {theirs} at {other} (donor={self.donor!r}). A pass without a previous one "
                "reads no messages on this architecture, so its state cannot stand in for one that does; use "
                "pass counts of 2 or more for the run and the donor.")

    def _run(self, model: "Model", cases: "CaseBatch") -> Result:
        import torch

        from evalrx.analyzers._internals.access import (
            decoder_stack,
            layer_points,
            media_positions,
            torch_module,
        )
        from evalrx.analyzers._internals.residual import residual_hooks
        from evalrx.analyzers._internals.targets import build_margin
        from evalrx.core.model import CaptureSpec

        base = model.loop_passes()
        if base is None:
            raise ValueError(f"{model!r} reports no pass count (loop_passes() is None)")
        base = int(base)
        other = self._donor_count(base, tuple(model.loop_choices()))
        module = torch_module(model, self.name)
        plan = decoder_stack(module).plan
        if not plan.looped:
            raise ValueError(f"{self.name}: this decoder has no looped block")
        gap = self._memory_gap(model, base, other)
        if gap:
            raise ValueError(gap)
        start = plan.loop_start
        offsets = layer_points(plan.loop_end - start, self.n_points)
        dst = [plan.step_of(start + offset, base - 1) for offset in offsets]
        with model.at_loop_passes(other):
            donor_plan = decoder_stack(module).plan
        src = [donor_plan.step_of(start + offset, other - 1) for offset in offsets]
        labels = [plan.labels()[step] for step in dst]
        spec = CaptureSpec(to_cpu=False)

        def last_row(inputs: Any, replace: "dict | None" = None) -> Any:
            with torch.no_grad(), residual_hooks(model, replace=replace, analyzer=self.name):
                trace = model.forward(inputs, capture={Capability.LOGITS}, spec=spec)
            return trace.require(Capability.LOGITS)[-1:].float()

        per_case: list[dict[str, Any]] = []
        curves: dict[str, dict[str, list[float]]] = {}
        skipped: Counter = Counter()
        slots: Counter = Counter()
        check_diff, check_scale = 0.0, 1.0
        for case in cases.stratified_head(self.max_cases):
            with torch.no_grad(), residual_hooks(model, capture=dict.fromkeys(dst), carried=True,
                                                 analyzer=self.name) as own:
                probe = model.forward(case.inputs, capture={Capability.LOGITS}, spec=spec)
            logits = probe.require(Capability.LOGITS)[-1:].float()
            margin, why = build_margin("prediction", logits, model=model, case=case)
            if margin is None:
                skipped[why] += 1
                continue
            with model.at_loop_passes(other), torch.no_grad(), residual_hooks(
                    model, capture=dict.fromkeys(src), carried=True, analyzer=self.name) as donor:
                donor_trace = model.forward(case.inputs, capture={Capability.LOGITS}, spec=spec)
            donor_logits = donor_trace.require(Capability.LOGITS)[-1:].float()
            donor_states = donor.captured
            for here, there in zip(dst, src):
                if own.captured[here].shape != donor_states[there].shape:
                    raise ValueError(
                        f"{self.name}: the state entering the last pass is {own.captured[here].shape[-1]} wide at "
                        f"{base} passes and {donor_states[there].shape[-1]} wide at {other}. A pass without a "
                        "previous one reads no messages on this architecture, so its state cannot stand in for "
                        "one that does; use pass counts of 2 or more for the run and the donor.")
            seq = probe.seq_len
            slot, media = media_positions(probe)
            last = seq - 1
            taken = set(media) | {last}
            groups = {"last": [last], "media": [p for p in media if p != last],
                      "text": [p for p in range(seq) if p not in taken]}
            groups = {name: positions for name, positions in groups.items() if positions}
            slots[slot or "none"] += 1

            m_run, m_donor = margin.value(logits), margin.value(donor_logits)
            own_top, donor_top = int(logits[-1].argmax()), int(donor_logits[-1].argmax())
            own_forms = set(margin.variants) | {margin.positive, own_top}
            effect = m_run - m_donor
            row: dict[str, Any] = {
                "sample_id": case.id,
                "xp_margin_run": round(m_run, 4),
                "xp_effect": round(effect, 4),
                "xp_effect_traceable": abs(effect) >= self.min_effect,
                "xp_donor_flips": donor_top not in own_forms,
            }

            def patched(site: int, positions: "list[int]", states: dict = donor_states) -> Any:
                state = states[src[site]]
                return last_row(case.inputs, {dst[site]: (positions, state[positions])})

            # The check, at every site: all positions in the donor's state is the donor's run.
            for site in range(len(dst)):
                diff = float((patched(site, list(range(seq))) - donor_logits).abs().max())
                check_diff = max(check_diff, diff)
                check_scale = max(check_scale, float(donor_logits.abs().max()))
            if abs(effect) >= self.min_effect or row["xp_donor_flips"]:
                shares: dict[str, list[float]] = {}
                for name, positions in groups.items():
                    rows = [patched(site, positions) for site in range(len(dst))]
                    if abs(effect) >= self.min_effect:
                        shares[name] = [round((m_run - margin.value(r)) / effect, 4) for r in rows]
                        row[f"xp_share_{name}"] = shares[name][0]
                    brings_it = int(rows[0][-1].argmax()) == donor_top
                    if row["xp_donor_flips"] and "xp_flip_group" not in row and brings_it:
                        row["xp_flip_group"] = name
                if shares:
                    curves[case.id] = shares
            per_case.append(row)

        if not per_case:
            raise ValueError(f"{self.name}: no case could be analysed (skipped: {dict(skipped)})")
        fidelity = {"faithful": check_diff <= 1e-3 * check_scale, "max_diff": round(check_diff, 6), "rtol": 1e-3,
                    "scale": round(check_scale, 4),
                    "scope": "every case and site: all positions in the donor's state must give the donor's logits"}
        if not fidelity["faithful"]:
            from evalrx.analyzers._internals.attn_tap import FidelityError

            raise FidelityError(
                f"{self.name}: with every position in the donor's state the run's logits differ from the "
                f"donor's by {check_diff:.3g}; the state entering the last pass is not all the last pass reads",
                fidelity)

        label_of = {case.id: getattr(case.label, "value", str(case.label)) for case in cases}

        def mean_shares(label: str) -> "dict[str, float]":
            out = {}
            for name in GROUPS:
                values = [c[name][0] for cid, c in curves.items() if label_of.get(cid) == label and name in c]
                if values:
                    out[name] = round(sum(values) / len(values), 4)
            return out

        def mean_curve(name: str) -> "list[float] | None":
            rows = [c[name] for c in curves.values() if name in c]
            return [round(sum(col) / len(rows), 4) for col in zip(*rows)] if rows else None

        n = len(per_case)
        flips = [r for r in per_case if r["xp_donor_flips"]]
        findings: dict[str, Any] = {
            "n_cases_analyzed": n,
            "n_traced": len(curves),
            "n_skipped": sum(skipped.values()),
            "skip_reasons": dict(skipped),
            "base_passes": base,
            "donor_passes": other,
            "sites": labels,
            "donor_sites": [donor_plan.labels()[step] for step in src],
            "execution": plan.describe(),
            "media_slot": next((s for s, _ in slots.most_common() if s != "none"), None),
            "patch_fidelity": fidelity,
            "mean_effect": round(sum(r["xp_effect"] for r in per_case) / n, 4),
            "frac_traceable": round(len(curves) / n, 4),
            "frac_donor_flips": round(len(flips) / n, 4),
            "flip_group_counts": dict(Counter(r.get("xp_flip_group", "none") for r in flips)),
            "mean_share_by_group": {label: mean_shares(label) for label in ("fail", "pass") if mean_shares(label)},
            "mean_share_curves": {name: mean_curve(name) for name in GROUPS if mean_curve(name) is not None},
            "per_case": per_case,
            "_caveat": (
                "Read on the next-token margin at the end of the prompt, for the answer the run gives at its "
                "own pass count. The donor is the same input at another pass count; only the state entering "
                "the last pass (at n_points > 1: a layer inside it) is exchanged, so a share says how much of "
                "the pass-count difference a group of positions hands to the last pass, not where it was "
                "computed. Shares of the groups need not add up to 1. A count the checkpoint was trained at "
                "less often can differ for that reason alone."
            ),
        }
        return Result(analyzer=self.name, model=repr(model), cases=cases, findings=findings,
                      artifacts={"share_curves": curves, "sites": labels})
