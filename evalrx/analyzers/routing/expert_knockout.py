"""Expert knockout — does the answer need the experts the router chose, and those in particular?

``router_usage`` says where a mixture-of-experts decoder sent its tokens. This
analyzer changes it. For a group of token positions and a band of layers it
rewrites what the routers hand their layers
(:mod:`~evalrx.analyzers._internals.routing`), runs the rest of the forward
again, and reads the margin of the answer the run gave
(:mod:`~evalrx.analyzers._internals.targets`). Two rewrites, each on its own:

* ``off``  — the chosen experts of these tokens contribute nothing (their
  factors are set to 0). What the layer adds for every token regardless of the
  router (the shared expert of the Qwen3.5-MoE family) still runs; on a model
  without one the tokens lose the layer's whole MLP write.
* ``next`` — the tokens are sent to the experts the router ranked just below
  the ones it chose, with the same factors. As much is written as before, by
  other experts.

``drop = m_run − m_edited`` in logits; positive = the edit hurts the answer.
The two drops answer different questions. ``off`` is how much the answer leans
on what the routed experts write at these tokens. ``next`` is how much of that
depends on the router's exact choice: ``specificity = drop_next / drop_off`` is
near 0 where the next-best experts do as well as the chosen ones and near 1
where running other experts is as bad as running none (it can pass 1: wrong
experts can hurt more than none).

Position groups: ``last`` (the final prompt position, where the answer is read
out), ``media`` (image / audio tokens, when the input has any) and ``text``
(the other prompt positions). Layer bands: the execution steps that have a
router, cut into ``n_bands`` consecutive parts; one edit covers one band, and a
case's reading is the mean over the bands. The per-band means are in
``drop_by_band``.

The check (``patch_fidelity``): writing every router's own choice back through
the same write path must leave the logits as they were, and every written
choice must be the one its layer's experts were called with (the override
raises otherwise).

The readings are effects of removing or replacing computation, at the first
answer token. They do not say what an expert computes, and a large ``off``
drop at a group is expected wherever the model needs its MLPs at all; compare
groups, bands, and FAIL against PASS.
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

GROUPS = ("last", "media", "text")
EDITS = ("off", "next")


def bands_of(steps: "list[int]", n_bands: int) -> "list[list[int]]":
    """*steps* cut into at most *n_bands* consecutive parts of near-equal size, none empty."""
    n = min(max(1, n_bands), len(steps))
    size, extra = divmod(len(steps), n)
    out, start = [], 0
    for index in range(n):
        end = start + size + (1 if index < extra else 0)
        out.append(steps[start:end])
        start = end
    return out


def position_groups(seq_len: int, media: "list[int]") -> "dict[str, list[int]]":
    """The non-empty groups of prompt positions: ``last``, ``media``, ``text``."""
    last = seq_len - 1
    taken = set(media) | {last}
    groups = {"last": [last], "media": [p for p in media if p != last],
              "text": [p for p in range(seq_len) if p not in taken]}
    return {name: positions for name, positions in groups.items() if positions}


@register_analyzer("expert_knockout")
class ExpertKnockoutAnalyzer(Analyzer):
    """Switch the chosen experts off, or send the tokens to the next-best ones, by position group and layer band.

    Hyper-parameters:
        n_bands:    consecutive parts the routed layer executions are cut into; one edit
                    covers one part. 1 = every routed layer at once.
        min_effect: smallest mean ``off`` drop (logits) for which the specificity is
                    reported; it is a ratio, and on a bf16 model logits are quantised to
                    ~0.06–0.125 at typical magnitudes.
        target:     ``"prediction"`` (the run's own answer) or ``"gold"``.
        max_cases:  label-stratified cap; 0 (the default) = every case. Cost per case:
                    2 + 2 × groups × ``n_bands`` logits-only forwards (20 with an image
                    and the default 3 bands).
    """

    name = "expert_knockout"
    description = (
        "Mixture-of-experts models only. For the answer position, the media tokens and the other "
        "prompt tokens in turn, switches the experts the router chose off, or sends the tokens to "
        "the next-best experts instead, in early, middle and late layers: how much the answer leans "
        "on the routed experts there, and how much on the router's exact choice."
    )
    requires = frozenset({Capability.ROUTING, Capability.LOGITS})
    #: routers are hooked and their calls counted by execution step
    execution_steps = True
    applies_to_modalities = frozenset({"text", "image", "audio", "video"})
    signal_docs = {
        "ek_margin": ("Answer margin", "Logit margin of the answer the run gives, nothing edited."),
        "ek_off_last": ("Margin lost, experts off at the answer position", "How much the answer margin falls when "
                        "the experts chosen for the final prompt position contribute nothing, averaged over the "
                        "layer bands. Higher means the answer leans more on what they write there."),
        "ek_off_media": ("Margin lost, experts off at the media tokens", "The same for the image / audio tokens."),
        "ek_off_text": ("Margin lost, experts off at the other prompt tokens", "The same for the prompt positions "
                        "that are neither media nor the last."),
        "ek_next_last": ("Margin lost, next-best experts at the answer position", "How much the answer margin falls "
                         "when the final prompt position is sent to the experts the router ranked just below its "
                         "choice, averaged over the layer bands."),
        "ek_next_media": ("Margin lost, next-best experts at the media tokens", "The same for the image / audio "
                          "tokens."),
        "ek_next_text": ("Margin lost, next-best experts at the other prompt tokens", "The same for the prompt "
                         "positions that are neither media nor the last."),
        "ek_specificity_last": ("Router's choice matters, answer position", "Margin lost with the next-best experts "
                                "as a share of the margin lost with the experts off: near 0 the next-best experts do "
                                "as well as the chosen ones, near 1 other experts are as bad as none."),
        "ek_specificity_media": ("Router's choice matters, media tokens", "The same for the image / audio tokens."),
        "ek_specificity_text": ("Router's choice matters, other prompt tokens", "The same for the prompt positions "
                                "that are neither media nor the last."),
        "ek_next_flips": ("Answer changes with next-best experts", "Sending one group of tokens to the next-best "
                          "experts in one layer band makes the run rank another token first."),
    }

    n_bands: int
    min_effect: float
    target: str
    max_cases: int

    def __init__(self, n_bands: int = 3, min_effect: float = 1.0, target: str = "prediction",
                 max_cases: int = 0) -> None:
        if n_bands < 1:
            raise ValueError(f"n_bands must be >= 1, got {n_bands}")
        if not min_effect > 0:
            raise ValueError(f"min_effect must be > 0 (the specificity divides by the drop), got {min_effect}")
        super().__init__(n_bands=n_bands, min_effect=min_effect, target=target, max_cases=max_cases)

    def config_gap(self, model: "Model") -> "str | None":
        """Why the routing of *model* cannot be rewritten (a router that returns its scores
        only, say). Not asked of weights that are not loaded yet."""
        from evalrx.analyzers._internals.routing import routing_write_gap

        if getattr(model, "_hf", True) is None:
            return None
        try:
            return routing_write_gap(model, self.name)
        except ValueError:      # no local module to inspect: the run itself says so
            return None

    def _run(self, model: "Model", cases: "CaseBatch") -> Result:
        import torch

        from evalrx.analyzers._internals.access import media_positions
        from evalrx.analyzers._internals.routing import (
            keep_rows,
            routing_capture,
            routing_override,
            routing_write_gap,
            send_to_next,
            switch_off,
        )
        from evalrx.analyzers._internals.targets import build_margin
        from evalrx.core.model import CaptureSpec

        gap = routing_write_gap(model, self.name)
        if gap:
            raise ValueError(gap)
        spec = CaptureSpec(to_cpu=False)
        makers = {"off": switch_off, "next": send_to_next}

        def last_row(inputs: Any, edits: dict) -> Any:
            with torch.no_grad(), routing_override(model, edits, self.name) as override:
                trace = model.forward(inputs, capture={Capability.LOGITS}, spec=spec)
                override.verify()
            return trace.require(Capability.LOGITS)[-1:].float()

        per_case: list[dict[str, Any]] = []
        curves: dict[str, dict[str, dict[str, list[float]]]] = {}
        skipped: Counter = Counter()
        slots: Counter = Counter()
        check_diff, check_scale = 0.0, 1.0
        n_experts = top_k = 0
        plan: Any = None
        steps: list[int] = []
        bands: list[list[int]] = []
        for case in cases.stratified_head(self.max_cases):
            with torch.no_grad(), routing_capture(model, self.name) as session:
                probe = model.forward(case.inputs, capture={Capability.LOGITS}, spec=spec)
                routing = session.take()
            plan, steps = session.stack.plan, session.router_steps
            bands = bands_of(steps, self.n_bands)
            first = routing[steps[0]]
            n_experts, top_k = first.n_experts, first.top_k
            if n_experts < 2 * top_k:
                raise ValueError(f"{self.name}: the routers choose {top_k} of {n_experts} experts; there are not "
                                 f"{top_k} others to send a token to")
            if int(first.chosen.shape[0]) != probe.seq_len:
                raise RuntimeError(f"{self.name}: the routers saw {int(first.chosen.shape[0])} rows for a sequence "
                                   f"of {probe.seq_len} tokens; it edits one sequence per forward")
            logits = probe.require(Capability.LOGITS)[-1:].float()
            margin, why = build_margin(self.target, logits, model=model, case=case)
            if margin is None:
                skipped[why] += 1
                continue
            m_run, own_top = margin.value(logits), int(logits[-1].argmax())
            own_forms = set(margin.variants) | {margin.positive, own_top}
            slot, media = media_positions(probe)
            groups = position_groups(probe.seq_len, media)
            slots[slot or "none"] += 1

            # The check: every router's own choice, written back, is the run itself.
            kept = last_row(case.inputs, {step: keep_rows() for step in steps})
            check_diff = max(check_diff, float((kept - logits).abs().max()))
            check_scale = max(check_scale, float(logits.abs().max()))

            row: dict[str, Any] = {"sample_id": case.id, "ek_margin": round(m_run, 4), "ek_next_flips": False}
            drops: dict[str, dict[str, list[float]]] = {}
            for name, positions in groups.items():
                drops[name] = {}
                for kind in EDITS:
                    values = []
                    for band in bands:
                        edited = last_row(case.inputs, {step: makers[kind](positions) for step in band})
                        values.append(round(m_run - margin.value(edited), 4))
                        if kind == "next" and int(edited[-1].argmax()) not in own_forms:
                            row["ek_next_flips"] = True
                    drops[name][kind] = values
                    row[f"ek_{kind}_{name}"] = round(sum(values) / len(values), 4)
                if row[f"ek_off_{name}"] >= self.min_effect:
                    row[f"ek_specificity_{name}"] = round(row[f"ek_next_{name}"] / row[f"ek_off_{name}"], 4)
            curves[case.id] = drops
            per_case.append(row)

        if not per_case:
            raise ValueError(f"{self.name}: no case could be analysed (skipped: {dict(skipped)})")
        fidelity = {"faithful": check_diff <= 1e-3 * check_scale, "max_diff": round(check_diff, 6), "rtol": 1e-3,
                    "scale": round(check_scale, 4),
                    "scope": "every case: each router's own choice written back must give the run's logits; "
                             "every written choice was the one its layer's experts were called with"}
        if not fidelity["faithful"]:
            from evalrx.analyzers._internals.attn_tap import FidelityError

            raise FidelityError(
                f"{self.name}: with every router's own choice written back the logits differ from the run's by "
                f"{check_diff:.3g}; the write path changes more than the routing", fidelity)

        labels = plan.labels()
        label_of = {case.id: getattr(case.label, "value", str(case.label)) for case in cases}

        def band_means(label: "str | None") -> "dict[str, dict[str, list[float]]]":
            out: dict[str, dict[str, list[float]]] = {}
            for name in GROUPS:
                rows = [c[name] for cid, c in curves.items() if name in c and label in (None, label_of.get(cid))]
                if rows:
                    out[name] = {kind: [round(sum(col) / len(rows), 4) for col in zip(*(r[kind] for r in rows))]
                                 for kind in EDITS}
            return out

        def mean_of(key: str) -> "float | None":
            values = [row[key] for row in per_case if row.get(key) is not None]
            return round(sum(values) / len(values), 4) if values else None

        n = len(per_case)
        findings: dict[str, Any] = {
            "n_cases_analyzed": n,
            "n_skipped": sum(skipped.values()),
            "skip_reasons": dict(skipped),
            "n_experts": n_experts,
            "top_k": top_k,
            "n_router_steps": len(steps),
            "bands": [{"first": labels[band[0]], "last": labels[band[-1]], "n_steps": len(band)} for band in bands],
            **({"execution": plan.describe()} if plan.looped else {}),
            "media_slot": next((s for s, _ in slots.most_common() if s != "none"), None),
            "target": self.target,
            "patch_fidelity": fidelity,
            "mean_margin": mean_of("ek_margin"),
            **{f"mean_{kind}_{name}": mean_of(f"ek_{kind}_{name}") for name in GROUPS for kind in EDITS
               if mean_of(f"ek_{kind}_{name}") is not None},
            **{f"mean_specificity_{name}": mean_of(f"ek_specificity_{name}") for name in GROUPS
               if mean_of(f"ek_specificity_{name}") is not None},
            "frac_next_flips": round(sum(bool(r["ek_next_flips"]) for r in per_case) / n, 4),
            "drop_by_band": {key: band_means(label) for key, label in (("all", None), ("fail", "fail"),
                                                                        ("pass", "pass")) if band_means(label)},
            "per_case": per_case,
            "_caveat": (
                "Read on the next-token margin at the end of the prompt. An edit removes or replaces what the "
                "routed experts write for one group of tokens in one band of layers and lets everything after "
                "it be recomputed, so a drop includes what later layers make of the change. 'off' leaves "
                "whatever the layer adds without the router (a shared expert) in place. A group with more "
                "tokens is a larger edit: compare the same group across bands and across FAIL and PASS, and "
                "read 'next' against 'off' (the specificity) rather than the groups against each other. It "
                "does not say what an expert computes."
            ),
        }
        return Result(analyzer=self.name, model=repr(model), cases=cases, findings=findings,
                      artifacts={"drops": curves, "bands": [[labels[step] for step in band] for band in bands]})
