"""Router usage — which experts a mixture-of-experts decoder sends its tokens to.

In a mixture-of-experts layer a router picks, for every token, a few of the
layer's experts. This analyzer reads those choices for every layer execution of
one forward per case (:mod:`~evalrx.analyzers._internals.routing`; nothing is
edited) and describes them.

Per case, averaged over the layer executions that have a router:

- ``ru_load_entropy``: how evenly the case's tokens are spread over the
  experts (entropy of the experts' shares of the choices, 1 = even, 0 = the
  same experts for every token);
- ``ru_experts_used``: the share of the experts that got at least one token;
- ``ru_top_weight``: the weight of a token's strongest expert among the ones
  chosen for it (1 / top_k = the chosen experts count the same; 1 = one of
  them does all the work);
- ``ru_media_text_js`` (a case with media tokens): how differently the media
  tokens and the text tokens are spread over the experts (Jensen-Shannon
  divergence, 0 = the same experts, 1 = disjoint experts).

On a looped model the same layer routes the same token once per pass:

- ``ru_pass_overlap``: how many of a token's experts a looped layer chooses
  again in the next pass (Jaccard overlap of the two sets, averaged over the
  tokens, the looped layers and the pairs of consecutive passes; 1 = the same
  experts at every pass). ``chance_overlap`` is what two unrelated choices
  give;
- ``ru_pass_overlap_answer``: the same at the last position of the prompt,
  where the answer is formed.

For the batch: the same readings per step (``by_step``), the overlap per pair
of passes, and ``fail_pass_load_js``: how differently the FAIL cases' tokens
and the PASS cases' tokens are spread over the experts, next to the same
number with the labels shuffled (two groups of finite size never have the same
spread, so the shuffled number is the line to compare with).

Everything here describes where tokens went. It does not say what an expert
computes, and a difference in routing between two groups is not a cause of
their difference in answers.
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


def _entropy_rows(counts: Any) -> Any:
    """Shannon entropy (nats) of each row of non-negative counts; 0 for an empty row."""
    import torch

    share = counts / counts.sum(-1, keepdim=True).clamp_min(1e-300)
    return -torch.xlogy(share, share).sum(-1)


def js_rows(a: Any, b: Any) -> Any:
    """Jensen-Shannon divergence of each pair of rows of counts, in ``[0, 1]`` (base 2);
    ``nan`` where one of the two rows is empty."""
    import math

    import torch

    a, b = a.double(), b.double()
    total_a, total_b = a.sum(-1, keepdim=True), b.sum(-1, keepdim=True)
    p, q = a / total_a.clamp_min(1e-300), b / total_b.clamp_min(1e-300)
    mid = ((p + q) / 2).clamp_min(1e-300)
    js = (torch.xlogy(p, p / mid).sum(-1) + torch.xlogy(q, q / mid).sum(-1)) / (2 * math.log(2))
    js = js.clamp(0.0, 1.0)
    js[(total_a.squeeze(-1) <= 0) | (total_b.squeeze(-1) <= 0)] = float("nan")
    return js


def js_divergence(a: Any, b: Any) -> "float | None":
    """Jensen-Shannon divergence of two count vectors, in ``[0, 1]`` (base 2); ``None``
    when one of them is empty."""
    value = float(js_rows(a[None], b[None])[0])
    return None if value != value else value


def chance_overlap(n_experts: int, top_k: int) -> float:
    """Mean Jaccard overlap of two independent uniform choices of *top_k* of *n_experts*."""
    from math import comb

    total = comb(n_experts, top_k)
    return sum(comb(top_k, shared) * comb(n_experts - top_k, top_k - shared) / total * shared / (2 * top_k - shared)
               for shared in range(max(0, 2 * top_k - n_experts), top_k + 1))


def _mean(values: "list[float]") -> "float | None":
    return round(sum(values) / len(values), 4) if values else None


@register_analyzer("router_usage")
class RouterUsageAnalyzer(Analyzer):
    """Expert usage per layer execution, and its repeat across the passes of a looped model.

    Hyper-parameters:
        max_cases:  label-stratified cap; 0 (the default) = every case. Cost: one
                    forward per case.
        n_shuffles: label shuffles behind ``fail_pass_load_js_shuffled``; 0 = no
                    FAIL / PASS comparison.
        seed:       seed of the shuffles.
    """

    name = "router_usage"
    description = (
        "Mixture-of-experts models only. Reads which experts every layer sends each token "
        "to: how evenly the experts are used, whether media and text tokens use different "
        "ones, whether FAIL and PASS cases do, and on a looped model whether a layer "
        "chooses the same experts again in the next pass."
    )
    requires = frozenset({Capability.ROUTING})
    #: routers are hooked and their calls counted by execution step
    execution_steps = True
    applies_to_modalities = frozenset({"text", "image", "audio", "video"})
    signal_docs = {
        "ru_load_entropy": ("Experts used evenly", "How evenly this case's tokens are spread over a layer's "
                            "experts, averaged over the layers: 1 means every expert gets the same share, low "
                            "means a few experts take most tokens."),
        "ru_experts_used": ("Share of experts used", "Share of a layer's experts that at least one token of this "
                            "case was sent to, averaged over the layers."),
        "ru_top_weight": ("Weight of the strongest expert", "Among the experts chosen for a token, the weight of "
                          "the strongest one, averaged over tokens and layers. Near 1 / top_k the chosen experts "
                          "share the work; near 1 one expert does it."),
        "ru_media_text_js": ("Media and text use different experts", "How differently the media tokens and the "
                             "text tokens of this case are spread over the experts (0 = the same experts, 1 = "
                             "disjoint), averaged over the layers."),
        "ru_pass_overlap": ("Same experts in the next pass", "Looped models: how many of a token's experts a looped "
                            "layer chooses again in the next pass (Jaccard overlap, 1 = the same experts at every "
                            "pass), averaged over tokens, looped layers and pairs of passes."),
        "ru_pass_overlap_answer": ("Same experts in the next pass, answer position", "The same overlap at the last "
                                   "position of the prompt, where the answer is formed."),
    }

    max_cases: int
    n_shuffles: int
    seed: int

    def __init__(self, max_cases: int = 0, n_shuffles: int = 200, seed: int = 0) -> None:
        if n_shuffles < 0:
            raise ValueError(f"n_shuffles must be >= 0, got {n_shuffles}")
        super().__init__(max_cases=max_cases, n_shuffles=n_shuffles, seed=seed)

    def _run(self, model: "Model", cases: "CaseBatch") -> Result:
        import math
        import random

        import torch

        from evalrx.analyzers._internals.access import media_positions
        from evalrx.analyzers._internals.routing import routing_capture

        per_case: list[dict[str, Any]] = []
        loads: dict[str, Any] = {}                     # case id -> (router steps, experts) counts
        step_rows: dict[int, dict[str, list[float]]] = {}
        pair_rows: dict[str, list[float]] = {}
        layer_rows: dict[int, list[float]] = {}
        slots: Counter = Counter()
        with routing_capture(model, self.name) as session:
            plan, steps = session.stack.plan, session.router_steps
            # looped layers with a router: their steps, one per pass, in pass order
            looped = {layer: plan.steps_of_layer(layer) for layer in range(plan.loop_start, plan.loop_end)
                      if session.routers[layer] is not None and plan.passes > 1}
            n_experts = top_k = 0
            for case in cases.stratified_head(self.max_cases):
                trace = model.forward(case.inputs, capture=set())
                routing = session.take()
                first = routing[steps[0]]
                n_experts, top_k = first.n_experts, first.top_k
                n_tokens = int(first.chosen.shape[0])
                if n_tokens != trace.seq_len:
                    raise RuntimeError(f"{self.name}: the routers saw {n_tokens} rows for a sequence of "
                                       f"{trace.seq_len} tokens; it reads one sequence per forward")
                slot, media = media_positions(trace)
                media_set = set(media)
                text = [i for i in range(n_tokens) if i not in media_set]
                ceiling = min(n_experts, n_tokens * top_k)   # experts a case of this length can reach

                # every router step at once: (steps, tokens, experts) "expert e was chosen for token t"
                member = torch.stack([routing[step].membership() for step in steps])
                load = member.sum(1).double()                                   # (steps, experts)
                readings = {
                    "load_entropy": (_entropy_rows(load) / math.log(ceiling) if ceiling > 1
                                     else torch.zeros(len(steps), dtype=torch.double)),
                    "experts_used": (load > 0).sum(-1).double() / ceiling,
                    "top_weight": torch.stack([routing[step].weights.max(dim=-1).values.mean()
                                               for step in steps]).double(),
                }
                if media and text:
                    readings["media_text_js"] = js_rows(member[:, media].sum(1), member[:, text].sum(1))
                for index, step in enumerate(steps):
                    row = step_rows.setdefault(step, {"load_entropy": [], "experts_used": [], "top_weight": [],
                                                      "media_text_js": []})
                    for key, values in readings.items():
                        row[key].append(float(values[index]))
                loads[case.id] = load

                entry: dict[str, Any] = {
                    "sample_id": case.id,
                    "n_tokens": n_tokens,
                    "ru_load_entropy": round(float(readings["load_entropy"].mean()), 4),
                    "ru_experts_used": round(float(readings["experts_used"].mean()), 4),
                    "ru_top_weight": round(float(readings["top_weight"].mean()), 4),
                }
                if "media_text_js" in readings:
                    entry["ru_media_text_js"] = round(float(readings["media_text_js"].mean()), 4)
                    slots[slot] += 1
                overlap, at_answer = [], []
                at = {step: index for index, step in enumerate(steps)}
                for layer, own in looped.items():
                    for index in range(len(own) - 1):
                        a, b = member[at[own[index]]], member[at[own[index + 1]]]
                        jaccard = (a & b).sum(-1).double() / (a | b).sum(-1).double()
                        mean = float(jaccard.mean())
                        overlap.append(mean)
                        at_answer.append(float(jaccard[-1]))
                        pair_rows.setdefault(f"{index + 1}-{index + 2}", []).append(mean)
                        layer_rows.setdefault(layer, []).append(mean)
                if overlap:
                    entry["ru_pass_overlap"] = _mean(overlap)
                    entry["ru_pass_overlap_answer"] = _mean(at_answer)
                per_case.append(entry)

        if not per_case:
            raise ValueError(f"{self.name}: no case could be analysed")
        labels = plan.labels()
        by_step = [{"step": step, "site": labels[step],
                    **{key: _mean([v for v in values if v == v]) for key, values in step_rows[step].items()
                       if any(v == v for v in values)}}
                   for step in steps]

        def mean_of(key: str) -> "float | None":
            return _mean([row[key] for row in per_case if row.get(key) is not None])

        findings: dict[str, Any] = {
            "n_cases_analyzed": len(per_case),
            "n_experts": n_experts,
            "top_k": top_k,
            "n_router_steps": len(steps),
            "n_layers": plan.n_steps,
            **({"execution": plan.describe()} if plan.looped else {}),
            "mean_load_entropy": mean_of("ru_load_entropy"),
            "mean_experts_used": mean_of("ru_experts_used"),
            "mean_top_weight": mean_of("ru_top_weight"),
            "by_step": by_step,
            "per_case": per_case,
        }
        if slots:
            findings["media_slot"] = slots.most_common(1)[0][0]
            findings["mean_media_text_js"] = mean_of("ru_media_text_js")
        if pair_rows:
            findings["mean_pass_overlap"] = mean_of("ru_pass_overlap")
            findings["mean_pass_overlap_answer"] = mean_of("ru_pass_overlap_answer")
            findings["chance_overlap"] = round(chance_overlap(n_experts, top_k), 4)
            findings["pass_overlap_by_pair"] = {pair: _mean(values) for pair, values in pair_rows.items()}
            findings["pass_overlap_by_layer"] = {f"L{layer}": _mean(values) for layer, values in layer_rows.items()}

        # FAIL against PASS: the spread of each group's tokens over the experts, per step
        label_of = {case.id: getattr(case.label, "value", str(case.label)) for case in cases}
        ids = list(loads)
        groups = [label_of.get(cid) for cid in ids]
        if self.n_shuffles and groups.count("fail") >= 2 and groups.count("pass") >= 2:
            stacked = torch.stack([loads[c] for c in ids])                      # (cases, steps, experts)

            def spread(assignment: "list[str | None]") -> float:
                fail = stacked[[g == "fail" for g in assignment]].sum(0)
                ok = stacked[[g == "pass" for g in assignment]].sum(0)
                return float(js_rows(fail, ok).nanmean())

            rng = random.Random(self.seed)
            shuffled = []
            for _ in range(self.n_shuffles):
                order = groups[:]
                rng.shuffle(order)
                shuffled.append(spread(order))
            shuffled.sort()
            observed = spread(groups)
            findings["fail_pass_load_js"] = round(observed, 5)
            findings["fail_pass_load_js_shuffled"] = round(sum(shuffled) / len(shuffled), 5)
            findings["fail_pass_load_js_shuffled_p95"] = round(shuffled[min(len(shuffled) - 1,
                                                                            int(0.95 * len(shuffled)))], 5)
            findings["fail_pass_shuffles_above"] = round(sum(v >= observed for v in shuffled) / len(shuffled), 4)
        findings["_caveat"] = (
            "Describes where tokens were sent, one forward per case on the prompt. It does not say what an "
            "expert computes. The readings of a case depend on its length (a short prompt cannot reach every "
            "expert; they are scaled by what its length allows). fail_pass_load_js is to be read against the "
            "shuffled-label numbers next to it, and a difference in routing is not a cause of a difference "
            "in answers."
        )
        return Result(analyzer=self.name, model=repr(model), cases=cases, findings=findings)
