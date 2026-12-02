"""Pass lens — what a looped model would answer after each pass over its shared block.

A looped transformer runs one block of its layers several times per token. This
analyzer reads the answer the model gives when the block has run once, twice,
... : at each pass count it runs one forward and reads the next-token
distribution at the end of the prompt, through the model's own output layers.

That reading is the state of the run's own pass ``k``, not of a different
computation. In the looped models registered here a pass does not know how
many passes follow it (Dory restarts each pass from the input section's output
plus the previous pass's state; the Inkling 2 loop restarts from the state
before the block and reads messages from the previous pass), so the state
after pass ``k`` of a longer run is the state a ``k``-pass run leaves its block
with. Running at ``k`` passes is therefore "stop after pass ``k`` and decode
with the output section". The lenses that decode a hidden state directly
(``logit_lens``, ``tuned_lens``) read the same states without the output
section, at every step.

Per case, against one target fixed at the run's own count (``"prediction"``:
the token the run answers with; ``"gold"``: the gold answer's first token):

- ``pl_prob_p<k>`` / ``pl_margin_p<k>``: the target's probability (summed over
  its surface forms, see :mod:`~evalrx.analyzers._internals.targets`) and its
  logit margin over the strongest other token, at ``k`` passes;
- ``pl_formed_pass``: the first count at which a form of the target ranks
  first; ``pl_settled_pass``: the first count from which it ranks first at
  every later count;
- ``pl_gain_fewer`` / ``pl_gain_more``: how much more probability the target
  gets at the best count below / above the run's own (negative: none of them
  beats the run's count);
- ``pl_top1_flip_rate``: the share of the other counts whose first-ranked token
  is not the run's;
- ``pl_kl_max``: the largest divergence of another count's distribution from
  the run's.

``loop_contrast`` asks the same question of whole generated answers (one
generation per count, scored). This reads one token position and costs one
forward per count, and it says how far the distribution moved where the answer
did not change.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from evalrx.core.analyzer import Analyzer
from evalrx.core.capability import Capability
from evalrx.core.registry import register_analyzer
from evalrx.core.result import Result

if TYPE_CHECKING:
    from evalrx.core.case import CaseBatch
    from evalrx.core.model import Model


def pass_name(passes: int) -> str:
    """The name a pass count goes by in the readings (``p3``)."""
    return f"p{int(passes)}"


@register_analyzer("pass_lens")
class PassLensAnalyzer(Analyzer):
    """The answer position's next-token distribution at every pass count.

    Hyper-parameters:
        target:    ``"prediction"`` (the token the run's own count ranks first, label
                   free) or ``"gold"`` (the gold answer's first token; a case without a
                   gold answer is skipped).
        passes:    the pass counts to read; ``None`` (the default) = every count the
                   model offers. The run's own count is always read.
        max_cases: label-stratified cap; 0 (the default) = every case. Cost: one
                   logits-only forward per case and count.
    """

    name = "pass_lens"
    description = (
        "Looped models only. Reads the answer token's probability after each number of "
        "passes over the model's shared block (one forward per count, decoded by the "
        "model's own output layers): at which pass the answer forms, whether it is "
        "settled at the run's count, and whether fewer or more passes favour it more."
    )
    requires = frozenset({Capability.LOGITS, Capability.LOOP_PASSES})
    #: the reading is the model's own output at each count; no layer is indexed
    execution_steps = True
    applies_to_modalities = frozenset({"text", "image", "audio", "video"})
    signal_docs = {
        "pl_prob_base": ("Answer probability, run's own pass count", "Probability of the target answer token at "
                         "the pass count the run uses."),
        "pl_formed_pass": ("Answer first ranks first (pass)", "The smallest pass count at which the target answer "
                           "token ranks first. Missing when it ranks first at no count."),
        "pl_settled_pass": ("Answer settled from (pass)", "The smallest pass count from which the target answer "
                            "token ranks first at every larger count. Missing when it does not rank first at the "
                            "largest count."),
        "pl_gain_fewer": ("Gain with fewer passes", "Target probability at the best pass count below the run's own, "
                          "minus its probability at the run's own. Positive means the model favoured this answer "
                          "more before it iterated as far as it does in the run."),
        "pl_gain_more": ("Gain with more passes", "Target probability at the best pass count above the run's own, "
                         "minus its probability at the run's own. Positive means more passes favour this answer "
                         "more: it was not settled at the run's count."),
        "pl_top1_flip_rate": ("First-ranked token moves with pass count", "Share of the other pass counts at which "
                              "the first-ranked next token is not the one the run's own count ranks first."),
        "pl_kl_max": ("Largest shift of the answer distribution", "Largest KL divergence of another pass count's "
                      "next-token distribution from the run's own. Near zero means the pass count barely changes "
                      "what the model is about to say."),
    }

    target: str
    passes: "tuple[int, ...] | None"
    max_cases: int

    def __init__(self, target: str = "prediction", passes: "Sequence[int] | None" = None,
                 max_cases: int = 0) -> None:
        from evalrx.analyzers._internals.targets import TARGETS

        if target not in TARGETS:
            raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
        super().__init__(target=target, passes=tuple(int(p) for p in passes) if passes is not None else None,
                         max_cases=max_cases)

    def _run(self, model: "Model", cases: "CaseBatch") -> Result:
        import torch

        from evalrx.analyzers._internals.targets import build_margin

        base = model.loop_passes()
        if base is None:
            raise ValueError(f"{model!r} reports no pass count (loop_passes() is None)")
        choices = tuple(model.loop_choices())
        wanted = self.passes if self.passes is not None else choices
        unknown = sorted(set(wanted) - set(choices))
        if unknown:
            raise ValueError(f"pass counts {unknown} are not among the model's {list(choices)}")
        counts = sorted({int(base), *(int(p) for p in wanted)})
        others = [k for k in counts if k != base]
        if not others:
            raise ValueError(f"{self.name}: no pass count to compare with the run's own ({base})")

        def last_row(inputs: Any, passes: int) -> Any:
            with model.at_loop_passes(passes):
                logits = model.forward(inputs, capture={Capability.LOGITS}).require(Capability.LOGITS)
            return logits[-1].detach().float().cpu()

        per_case: list[dict[str, Any]] = []
        curves: dict[str, dict[str, Any]] = {}
        skipped: Counter = Counter()
        for case in cases.stratified_head(self.max_cases):
            rows = {base: last_row(case.inputs, base)}
            margin, why = build_margin(self.target, rows[base][None], model=model, case=case)
            if margin is None:
                skipped[why] += 1
                continue
            own, _ = build_margin("prediction", rows[base][None], model=model, case=case)
            for k in others:
                rows[k] = last_row(case.inputs, k)
            forms = list(margin.variants) or [margin.positive]
            own_forms = set(own.variants) | {own.positive} if own is not None else {int(rows[base].argmax())}
            log_p = {k: torch.log_softmax(rows[k].double(), dim=-1) for k in counts}
            prob = {k: float(log_p[k][forms].exp().sum()) for k in counts}
            ranks_first = {k: int(rows[k].argmax()) in set(forms) for k in counts}
            flipped = {k: int(rows[k].argmax()) not in own_forms for k in others}
            kl = {k: float((log_p[base].exp() * (log_p[base] - log_p[k])).sum()) for k in others}

            row: dict[str, Any] = {"sample_id": case.id, "pl_prob_base": round(prob[base], 4)}
            for k in counts:
                row[f"pl_prob_{pass_name(k)}"] = round(prob[k], 4)
                row[f"pl_margin_{pass_name(k)}"] = round(margin.value(rows[k][None]), 4)
            formed = [k for k in counts if ranks_first[k]]
            if formed:
                row["pl_formed_pass"] = formed[0]
            if ranks_first[counts[-1]]:
                # the run of counts, from the largest down, at which the target ranks first
                settled = counts[-1]
                for k in reversed(counts):
                    if not ranks_first[k]:
                        break
                    settled = k
                row["pl_settled_pass"] = settled
            fewer, more = [k for k in others if k < base], [k for k in others if k > base]
            if fewer:
                row["pl_gain_fewer"] = round(max(prob[k] for k in fewer) - prob[base], 4) + 0.0   # no -0.0
            if more:
                row["pl_gain_more"] = round(max(prob[k] for k in more) - prob[base], 4) + 0.0
            row["pl_top1_flip_rate"] = round(sum(flipped.values()) / len(others), 4)
            row["pl_kl_max"] = round(max(max(kl.values()), 0.0), 4)
            per_case.append(row)
            curves[case.id] = {"p_target": {pass_name(k): round(prob[k], 4) for k in counts},
                               "ranks_first": {pass_name(k): ranks_first[k] for k in counts}}

        if not per_case:
            raise ValueError(f"{self.name}: no case could be analysed (skipped: {dict(skipped)})")
        label_of = {case.id: getattr(case.label, "value", str(case.label)) for case in cases}

        def mean_curve(label: str) -> "dict[str, float] | None":
            rows_ = [c["p_target"] for cid, c in curves.items() if label_of.get(cid) == label]
            if not rows_:
                return None
            return {pass_name(k): round(sum(r[pass_name(k)] for r in rows_) / len(rows_), 4) for k in counts}

        n = len(per_case)
        findings: dict[str, Any] = {
            "n_cases_analyzed": n,
            "n_skipped": sum(skipped.values()),
            "skip_reasons": dict(skipped),
            "target": self.target,
            "base_passes": int(base),
            "passes": {pass_name(k): k for k in counts},
            "mean_p_target_by_pass": {label: curve for label in ("fail", "pass")
                                      if (curve := mean_curve(label)) is not None},
            "frac_ranks_first_by_pass": {
                pass_name(k): round(sum(c["ranks_first"][pass_name(k)] for c in curves.values()) / n, 4)
                for k in counts},
            "mean_top1_flip_rate": round(sum(r["pl_top1_flip_rate"] for r in per_case) / n, 4),
            "per_case": per_case,
            "_caveat": (
                "Read at the end of the prompt (the first answer token), one forward per pass count. The "
                "target is fixed at the run's own count, so with target='prediction' it ranks first there by "
                "construction. A count the checkpoint was trained at less often can answer worse for that "
                "reason alone."
            ),
        }
        return Result(analyzer=self.name, model=repr(model), cases=cases, findings=findings,
                      artifacts={"curves": curves})
