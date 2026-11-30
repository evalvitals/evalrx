"""Routing patching — how much of the media's effect on the answer passes through the routers' choices?

A mixture-of-experts layer does two things with a token's state: its router
picks a few experts from it, and those experts transform it. When the input
changes, the answer can move because the states the experts read changed, or
because the routers now send the tokens to other experts. ``causal_trace``
corrupts the media tokens and restores whole hidden states; this analyzer
exchanges the routers' choices alone
(:mod:`~evalrx.analyzers._internals.routing`).

Per case there are two runs of the same tokens: the clean one, and one with the
media corrupted (``causal_trace``'s corruption: Gaussian noise on the media
embeddings, or a flat gray image of the same size). ``effect = m_clean −
m_corrupt`` on the margin of the clean run's answer
(:mod:`~evalrx.analyzers._internals.targets`). Then, at every layer execution
that has a router and for one group of positions at a time, the routing of one
run (which experts, with which factors) is written into the other, and the rest
of the forward is recomputed:

* ``carry(g) = (m_clean − m_clean[routing of the corrupted run at g]) / effect``
  — the share of the damage that appears when the media stay intact and only
  the routers' choices at ``g`` are the corrupted run's;
* ``restore(g) = (m_corrupt[routing of the clean run at g] − m_corrupt) / effect``
  — the share that comes back when the media stay corrupted and only the
  choices at ``g`` are the clean run's.

Groups: ``all`` positions, ``media`` (the corrupted tokens themselves),
``text`` (the other prompt positions) and ``last`` (the final prompt position).
Both near 0: the routers' choices do not carry the media's effect, the states
the experts read do. ``carry`` or ``restore`` near 1: fixing which experts run
is enough to make or undo the damage. The two need not agree, and the shares of
the groups need not add up (a choice written at one layer changes the states
every later router reads; those later choices are written too, so the edit is
"all routers at these positions held at the other run's choices").

``overlap(g)`` needs no edit: how many of a token's experts the two runs share
(Jaccard overlap of the two chosen sets, averaged over the tokens of ``g`` and
the routed layers; 1 = the corruption did not re-route these tokens).
``chance_overlap`` is what two unrelated choices give.

The check (``patch_fidelity``): every router's own choice written back through
the same write path must leave the clean logits as they were, and every written
choice must be the one its layer's experts were called with.

When corrupting the media barely moves the margin (``|effect| < min_effect``)
there is nothing to place; the case reports the effect and the overlaps only.
"""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

from evalrx.analyzers._internals.seeds import case_seed
from evalrx.core.analyzer import Analyzer
from evalrx.core.capability import Capability
from evalrx.core.registry import register_analyzer
from evalrx.core.result import Result

if TYPE_CHECKING:
    from evalrx.core.case import CaseBatch
    from evalrx.core.model import Model

CORRUPTIONS = ("noise", "gray")
GROUPS = ("all", "media", "text", "last")


@register_analyzer("routing_patching")
class RoutingPatchingAnalyzer(Analyzer):
    """Exchange the routers' choices between a clean run and a run with the media corrupted.

    Hyper-parameters:
        corruption:  ``"noise"`` (default, any media) or ``"gray"`` (images / video).
        noise_scale: noise std as a multiple of the media embeddings' std.
        min_effect:  smallest ``|m_clean − m_corrupt|`` (logits) worth placing; the shares
                     divide by it (see ``causal_trace`` on bf16 logits).
        target:      ``"prediction"`` or ``"gold"``.
        seed:        noise seed, combined with each case's content.
        max_cases:   label-stratified cap; 0 (the default) = every case. Cost per case:
                     3 logits-only forwards, and 8 more when the effect is traceable.
    """

    name = "routing_patching"
    description = (
        "Mixture-of-experts models with media only. Corrupts the image/audio tokens, then writes "
        "the corrupted run's expert choices into the clean run and the clean run's into the "
        "corrupted one, for all positions, the media tokens, the other prompt tokens and the "
        "answer position: how much of the media's effect on the answer goes through which "
        "experts the routers pick."
    )
    requires = frozenset({Capability.ROUTING, Capability.HIDDEN_STATES, Capability.LOGITS})
    applies_to_modalities = frozenset({"image", "video", "audio"})
    requires_modalities = frozenset({"image", "video", "audio"})
    #: routers are hooked and their calls counted by execution step
    execution_steps = True
    #: the noise corruption overwrites the media tokens' state entering the first layer
    writes_residual = True
    signal_docs = {
        "rp_margin_clean": ("Clean answer margin", "Logit margin of the target answer token with the media intact."),
        "rp_media_effect": ("Margin lost to corrupt media", "How much the answer margin falls when the media tokens "
                            "are corrupted; near zero = the answer did not depend on the media."),
        "rp_effect_traceable": ("Media effect traceable", "Corrupting the media moved the margin by at least "
                                "min_effect, so the effect could be placed on the routers' choices."),
        "rp_overlap_media": ("Same experts under corruption, media tokens", "How many of a media token's experts the "
                             "clean run and the corrupted run share (1 = the same experts), averaged over the media "
                             "tokens and the routed layers."),
        "rp_overlap_text": ("Same experts under corruption, other prompt tokens", "The same for the prompt positions "
                            "that are neither media nor the last."),
        "rp_overlap_last": ("Same experts under corruption, answer position", "The same at the final prompt "
                            "position."),
        "rp_carry_all": ("Damage done by the routing alone", "Share of the lost margin that appears when the media "
                         "stay intact and every router uses the corrupted run's expert choices."),
        "rp_carry_media": ("Damage done by the media tokens' routing", "The same with only the media tokens' "
                           "choices taken from the corrupted run."),
        "rp_carry_text": ("Damage done by the other prompt tokens' routing", "The same with only the choices of the "
                          "prompt positions that are neither media nor the last."),
        "rp_carry_last": ("Damage done by the answer position's routing", "The same with only the final prompt "
                          "position's choices."),
        "rp_restore_all": ("Margin restored by the routing alone", "Share of the lost margin that comes back when "
                           "the media stay corrupted and every router uses the clean run's expert choices."),
        "rp_restore_media": ("Margin restored by the media tokens' routing", "The same with only the media tokens' "
                             "choices taken from the clean run."),
        "rp_restore_text": ("Margin restored by the other prompt tokens' routing", "The same with only the choices "
                            "of the prompt positions that are neither media nor the last."),
        "rp_restore_last": ("Margin restored by the answer position's routing", "The same with only the final prompt "
                            "position's choices."),
    }

    corruption: str
    noise_scale: float
    min_effect: float
    target: str
    seed: int
    max_cases: int

    def __init__(self, corruption: str = "noise", noise_scale: float = 3.0, min_effect: float = 1.0,
                 target: str = "prediction", seed: int = 0, max_cases: int = 0) -> None:
        if corruption not in CORRUPTIONS:
            raise ValueError(f"corruption must be one of {CORRUPTIONS}, got {corruption!r}")
        if not min_effect > 0:
            raise ValueError(f"min_effect must be > 0 (the shares divide by the effect), got {min_effect}")
        super().__init__(corruption=corruption, noise_scale=noise_scale, min_effect=min_effect, target=target,
                         seed=seed, max_cases=max_cases)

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

        from evalrx.analyzers._internals.access import media_positions, torch_module
        from evalrx.analyzers._internals.residual import residual_hooks
        from evalrx.analyzers._internals.routing import (
            force_rows,
            keep_rows,
            routing_capture,
            routing_override,
            routing_write_gap,
        )
        from evalrx.analyzers._internals.targets import build_margin
        from evalrx.analyzers.patching.causal_trace import (
            _noised,
            corrupted_variants,
            deepstack_mergers,
        )
        from evalrx.analyzers.routing.router_usage import chance_overlap
        from evalrx.core.model import CaptureSpec

        gap = routing_write_gap(model, self.name)
        if gap:
            raise ValueError(gap)
        mergers = deepstack_mergers(torch_module(model, self.name))
        spec = CaptureSpec(to_cpu=False)

        def run(variant: "tuple[Any, dict, Any] | None", inputs: Any, edits: "dict | None" = None,
                read: bool = False) -> "tuple[Any, Any, dict]":
            """One forward of the clean input (*variant* ``None``) or of a corrupted variant, with
            the routing *edits*: ``(trace, last-row logits, the routing by step when *read*)``."""
            plan, store, gen = ({}, None, None) if variant is None else (variant[1], *variant[2])
            noised = _noised(mergers, store, self.noise_scale, gen) if store is not None else nullcontext()
            capture: Any = routing_capture(model, self.name, raw=True) if read else nullcontext()
            override: Any = routing_override(model, edits, self.name) if edits else nullcontext()
            with torch.no_grad(), noised, residual_hooks(model, replace=plan, analyzer=self.name), \
                    capture as reading, override as writing:
                trace = model.forward(inputs if variant is None else variant[0], capture={Capability.LOGITS},
                                      spec=spec)
                routing = reading.take() if read else {}
                if edits:
                    writing.verify()
            return trace, trace.require(Capability.LOGITS)[-1:].float(), routing

        per_case: list[dict[str, Any]] = []
        skipped: Counter = Counter()
        slots: Counter = Counter()
        check_diff, check_scale = 0.0, 1.0
        n_experts = top_k = n_steps = 0
        plan_info: Any = None
        for case in cases.stratified_head(self.max_cases):
            with torch.no_grad(), residual_hooks(model, capture={0: None}, carried=True, analyzer=self.name) as own, \
                    routing_capture(model, self.name, raw=True) as session:
                probe = model.forward(case.inputs, capture={Capability.LOGITS}, spec=spec)
                clean = session.take()
            plan_info, steps = session.stack.plan, session.router_steps
            first = clean[steps[0]]
            n_experts, top_k, n_steps = first.n_experts, first.top_k, len(steps)
            if int(first.chosen.shape[0]) != probe.seq_len:
                raise RuntimeError(f"{self.name}: the routers saw {int(first.chosen.shape[0])} rows for a sequence "
                                   f"of {probe.seq_len} tokens; it edits one sequence per forward")
            slot, media = media_positions(probe)
            if not media:
                skipped["no_media_tokens"] += 1
                continue
            logits = probe.require(Capability.LOGITS)[-1:].float()
            margin, why = build_margin(self.target, logits, model=model, case=case)
            if margin is None:
                skipped[why] += 1
                continue
            m_clean = margin.value(logits)

            # The check: every router's own choice, written back, is the run itself.
            kept = run(None, case.inputs, {step: keep_rows() for step in steps})[1]
            check_diff = max(check_diff, float((kept - logits).abs().max()))
            check_scale = max(check_scale, float(logits.abs().max()))

            variants, why = corrupted_variants(
                case.inputs, self.corruption, slot=slot, media=media, embeddings=own.captured[0][media],
                deepstack=bool(mergers), noise_scale=self.noise_scale, n_noise=1, seed=case_seed(self.seed, case))
            if not variants:
                skipped[why] += 1
                continue
            variant = variants[0]
            other, corrupt_logits, corrupt = run(variant, case.inputs, read=True)
            if other.token_ids != probe.token_ids:      # a gray image that re-tokenised differently
                skipped["corruption_misaligned"] += 1
                continue
            m_corrupt = margin.value(corrupt_logits)
            effect = m_clean - m_corrupt
            seq, last = probe.seq_len, probe.seq_len - 1
            taken = set(media) | {last}
            groups = {"all": list(range(seq)), "media": [p for p in media if p != last],
                      "text": [p for p in range(seq) if p not in taken], "last": [last]}
            groups = {name: positions for name, positions in groups.items() if positions}
            slots[slot] += 1

            row: dict[str, Any] = {
                "sample_id": case.id,
                "rp_margin_clean": round(m_clean, 4),
                "rp_media_effect": round(effect, 4),
                "rp_effect_traceable": abs(effect) >= self.min_effect,
            }
            # how many of a token's experts the two runs share, per routed step
            jaccard = []
            for step in steps:
                a, b = clean[step].membership(), corrupt[step].membership()
                jaccard.append((a & b).sum(-1).double() / (a | b).sum(-1).double())
            shared = torch.stack(jaccard)                                   # (steps, tokens)
            for name in ("media", "text", "last"):
                if name in groups:
                    row[f"rp_overlap_{name}"] = round(float(shared[:, groups[name]].mean()), 4)
            if abs(effect) >= self.min_effect:
                for name, positions in groups.items():
                    carried = run(None, case.inputs, {s: force_rows(positions, corrupt[s].raw) for s in steps})[1]
                    restored = run(variant, case.inputs, {s: force_rows(positions, clean[s].raw) for s in steps})[1]
                    row[f"rp_carry_{name}"] = round((m_clean - margin.value(carried)) / effect, 4)
                    row[f"rp_restore_{name}"] = round((margin.value(restored) - m_corrupt) / effect, 4)
            per_case.append(row)
            del clean, corrupt, own

        if not per_case:
            raise ValueError(f"{self.name}: no case could be analysed (skipped: {dict(skipped)})")
        fidelity = {"faithful": check_diff <= 1e-3 * check_scale, "max_diff": round(check_diff, 6), "rtol": 1e-3,
                    "scale": round(check_scale, 4),
                    "scope": "every case: each router's own choice written back must give the clean logits; "
                             "every written choice was the one its layer's experts were called with"}
        if not fidelity["faithful"]:
            from evalrx.analyzers._internals.attn_tap import FidelityError

            raise FidelityError(
                f"{self.name}: with every router's own choice written back the logits differ from the run's by "
                f"{check_diff:.3g}; the write path changes more than the routing", fidelity)

        label_of = {case.id: getattr(case.label, "value", str(case.label)) for case in cases}

        def mean_of(key: str, label: "str | None" = None) -> "float | None":
            values = [row[key] for row in per_case
                      if row.get(key) is not None and label in (None, label_of.get(row["sample_id"]))]
            return round(sum(values) / len(values), 4) if values else None

        def shares(label: "str | None") -> "dict[str, dict[str, float]]":
            out: dict[str, dict[str, float]] = {}
            for kind in ("carry", "restore"):
                values = {name: mean_of(f"rp_{kind}_{name}", label) for name in GROUPS}
                if any(v is not None for v in values.values()):
                    out[kind] = {name: v for name, v in values.items() if v is not None}
            return out

        n = len(per_case)
        traced = [row for row in per_case if row["rp_effect_traceable"]]
        findings: dict[str, Any] = {
            "n_cases_analyzed": n,
            "n_traced": len(traced),
            "n_skipped": sum(skipped.values()),
            "skip_reasons": dict(skipped),
            "n_experts": n_experts,
            "top_k": top_k,
            "n_router_steps": n_steps,
            **({"execution": plan_info.describe()} if plan_info.looped else {}),
            "media_slot": slots.most_common(1)[0][0] if slots else None,
            "corruption": self.corruption,
            "deepstack_layers": len(mergers),
            "target": self.target,
            "patch_fidelity": fidelity,
            "mean_media_effect": mean_of("rp_media_effect"),
            "frac_traceable": round(len(traced) / n, 4),
            "chance_overlap": round(chance_overlap(n_experts, top_k), 4),
            "mean_overlap": {name: mean_of(f"rp_overlap_{name}") for name in ("media", "text", "last")
                             if mean_of(f"rp_overlap_{name}") is not None},
            "mean_share_by_group": {key: shares(label) for key, label in (("all", None), ("fail", "fail"),
                                                                           ("pass", "pass")) if shares(label)},
            "per_case": per_case,
            "_caveat": (
                "Read on the next-token margin at the end of the prompt. The routing of one run is written "
                "into the other at every routed layer for one group of positions, and everything else is "
                "recomputed: a share says how much of the media's effect appears or comes back when only "
                "which experts run (and with which factors) is exchanged, not where the effect was computed. "
                "carry and restore need not agree, and the groups' shares need not add up to the 'all' share. "
                "The corruption is one noise sample per case (or one gray image); an overlap below 1 at "
                "the corrupted tokens themselves is expected. It does not say what an expert computes."
            ),
        }
        return Result(analyzer=self.name, model=repr(model), cases=cases, findings=findings)
