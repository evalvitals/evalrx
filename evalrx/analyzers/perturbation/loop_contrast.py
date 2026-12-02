"""Loop-contrast — the same question at the other pass counts of a looped model.

Black-box (``GENERATE`` + ``LOOP_PASSES``). A looped transformer runs one block
of layers several times per token and reads the number of passes from its
config, so the same weights can answer with less or more computation per token
(:class:`~evalrx.core.spec.LoopSpec`). This analyzer re-asks every case at each
pass count and scores each answer. Nothing but the pass count differs between
the re-asks: same prompt, same media, same decoding.

The output has the shape ``prompt_contrast`` gives, with pass counts in the
place of prompt strategies, so the paired statistics read it unchanged:

- ``findings["by_strategy"] = {name: {case_id: 0/1}}`` where ``"baseline"`` is
  the pass count the run itself uses and ``"p<n>"`` is the count *n*. The
  baseline is asked again too, not read from ``case.observed``: it is the
  control the other counts are paired against (a sampling model answers one
  question two ways without any change).
- ``findings["passes"] = {name: n}`` maps the names back to the counts.
- per case, ``pass_sensitivity``: how often the answer differs across the
  counts, by a coarse answer key. It does not look at whether any answer is
  correct, so it enters label-association statistics as a signal.

What a difference means: an answer that holds at every count does not depend
on how much the block iterates; one that changes below the run's count needed
the passes it got; one that changes above it was not settled yet. Which of the
changes repaired or broke the answer is kept in the artifacts (it is the label
in another form).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Callable, Optional

from evalrx.analyzers.perturbation.prompt_contrast import _default_score, _norm_answer
from evalrx.core.analyzer import Analyzer
from evalrx.core.capability import Capability
from evalrx.core.registry import register_analyzer
from evalrx.core.result import Result

if TYPE_CHECKING:
    from evalrx.core.case import CaseBatch
    from evalrx.core.model import Model

BASELINE = "baseline"


def strategy_name(passes: int) -> str:
    """The name a pass count goes by in ``by_strategy`` / ``outputs``."""
    return f"p{int(passes)}"


def _sensitivity(keys: "list[str]") -> "float | None":
    """Share of the answers that are not the most common one (0 = the same at every count)."""
    from collections import Counter

    if len(keys) < 2:
        return None
    return round(1.0 - Counter(keys).most_common(1)[0][1] / len(keys), 4)


@register_analyzer("loop_contrast")
class LoopContrastAnalyzer(Analyzer):
    """Paired pass-count contrast over the whole batch.

    Hyper-parameters:
        passes:     the pass counts to compare with the run's own; ``None`` (the
                    default) = every count the model offers
                    (``model.loop_choices()``). The run's own count is always
                    asked, as the baseline.
        score_fn:   ``(case, answer) -> bool | None`` answer scorer. Defaults to
                    the rubric scorer ``prompt_contrast`` uses.
        max_cases:  cap on cases (cost = one generation per case and count);
                    0 (the default) = every case.
        gen_kwargs: per-call generation settings for every re-ask, baseline
                    included; ``None`` (the default) = the model's own settings.
    """

    name = "loop_contrast"
    description = (
        "Looped models only. Re-asks each question at every other number of passes "
        "over the model's shared block (same prompt, same decoding) and scores each "
        "answer — whether a failure depends on how much the model iterates: gone with "
        "more passes (not settled yet), gone with fewer (iterated past a right answer), "
        "or the same at every count."
    )
    requires = frozenset({Capability.GENERATE, Capability.LOOP_PASSES})
    applies_to_modalities = frozenset({"text", "image"})
    signal_docs = {
        "base_passes": "The pass count the run itself uses: the baseline every other count is compared with.",
        "n_cases": "How many cases were re-asked at each pass count.",
        "n_strategies": "How many pass counts were compared, including the run's own.",
        "n_unscored": "Answers that could not be graded, so they enter no comparison.",
        "pass_sensitivity": ("Answer moves with pass count", "How much this case's answer changed across the pass "
                             "counts. 0 means every count produced the same answer; high means the answer depends "
                             "on how many passes the looped block makes. Independent of whether any answer was "
                             "correct."),
        "success_rate_baseline": ("Correct, run's own pass count", "Share correct when re-asked at the pass count "
                                  "the run uses — the line every other count is measured against."),
    }

    passes: "tuple[int, ...] | None"
    score_fn: Callable[[Any, str], Optional[bool]] | None
    max_cases: int
    gen_kwargs: "dict[str, Any] | None"

    def __init__(
        self,
        passes: "Sequence[int] | None" = None,
        score_fn: Callable[[Any, str], Optional[bool]] | None = None,
        max_cases: int = 0,
        gen_kwargs: "dict[str, Any] | None" = None,
    ) -> None:
        super().__init__(passes=tuple(int(p) for p in passes) if passes is not None else None,
                         score_fn=score_fn, max_cases=max_cases,
                         gen_kwargs=dict(gen_kwargs) if gen_kwargs else None)

    def _run(self, model: "Model", cases: "CaseBatch") -> Result:
        score = self.score_fn or _default_score
        base = model.loop_passes()
        if base is None:
            raise ValueError(f"{model!r} reports no pass count (loop_passes() is None)")
        choices = tuple(model.loop_choices())
        wanted = self.passes if self.passes is not None else choices
        unknown = sorted(set(wanted) - set(choices))
        if unknown:
            raise ValueError(f"pass counts {unknown} are not among the model's {list(choices)}")
        others = sorted(p for p in set(wanted) if p != base)
        counts: dict[str, int] = {BASELINE: int(base), **{strategy_name(p): p for p in others}}

        selected = cases.stratified_head(self.max_cases)
        inputs = [case.inputs for case in selected]   # unchanged: only the pass count differs
        by_strategy: dict[str, dict[str, float]] = {s: {} for s in counts}
        answers: dict[str, dict[str, str]] = {s: {} for s in counts}
        outputs: dict[str, dict[str, str]] = {s: {} for s in counts}  # untruncated
        n_unscored = 0
        for strategy, passes in counts.items():
            # one batch per count: the count is a setting of the model, not of a call
            with model.at_loop_passes(passes):
                replies = model.generate_batch(inputs, **dict(self.gen_kwargs or {}))
            for case, out in zip(selected, replies):
                out = str(out)
                answers[strategy][case.id] = out[:200]
                outputs[strategy][case.id] = out
                verdict = score(case, out)
                if verdict is None:
                    n_unscored += 1
                    continue
                by_strategy[strategy][case.id] = float(bool(verdict))

        # Repair / breakage relative to the run's own count: the label in another form
        # (fixed can only fire on a baseline failure), so it stays in the artifacts.
        scored_base = by_strategy[BASELINE]
        flips: list[dict[str, Any]] = []
        for case in selected:
            if case.id not in scored_base:
                continue
            entry: dict[str, Any] = {"sample_id": case.id}
            for strategy in counts:
                if strategy != BASELINE and case.id in by_strategy[strategy]:
                    entry[f"fixed_by_{strategy}"] = bool(scored_base[case.id] == 0.0
                                                         and by_strategy[strategy][case.id] == 1.0)
                    entry[f"broken_by_{strategy}"] = bool(scored_base[case.id] == 1.0
                                                          and by_strategy[strategy][case.id] == 0.0)
            flips.append(entry)

        per_case: list[dict[str, Any]] = []
        for case in selected:
            sens = _sensitivity([_norm_answer(answers[s][case.id]) for s in counts if case.id in answers[s]])
            if sens is not None:
                per_case.append({"sample_id": case.id, "pass_sensitivity": sens})

        findings: dict[str, Any] = {
            "n_cases": len(selected),
            "n_strategies": len(counts),
            "n_unscored": n_unscored,
            "base_passes": int(base),
            "passes": counts,
            "by_strategy": by_strategy,
            "per_case": per_case,
        }
        for strategy, scored in by_strategy.items():
            if scored:
                findings[f"success_rate_{strategy}"] = round(sum(scored.values()) / len(scored), 4)
        for strategy in counts:
            if strategy != BASELINE:
                findings[f"n_fixed_by_{strategy}"] = sum(1 for e in flips if e.get(f"fixed_by_{strategy}"))
                findings[f"n_broken_by_{strategy}"] = sum(1 for e in flips if e.get(f"broken_by_{strategy}"))

        return Result(
            analyzer=self.name,
            model=repr(model),
            cases=cases,
            findings=findings,
            artifacts={"answers": answers, "outputs": outputs, "per_case": flips},
        )
