"""Analyzer — the sklearn-like estimator at the heart of EvalRX.

Consistent contract, every analyzer:
  - is configured with hyper-parameters in ``__init__`` (stored, introspectable
    via ``get_params``/``set_params`` — exactly like a scikit-learn estimator),
  - declares the capabilities it ``requires``,
  - runs via ``run(model, data) -> Result``.

``run`` normalises ``data`` into a :class:`CaseBatch`, verifies the model
provides the required capabilities (clear :class:`CapabilityError` otherwise),
then delegates to the subclass's :meth:`_run`.  Subclasses implement only
``_run`` and never repeat the boilerplate.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Generator, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

from evalrx.core.capability import STACK_CAPABILITIES, Capability, CapabilityError, LoopedStackError
from evalrx.core.case import CaseBatch, FailureCase, as_casebatch

if TYPE_CHECKING:
    from evalrx.core.model import Model
    from evalrx.core.result import Result


def labelled_answers(model: "Model", cases: Iterable[FailureCase], **kwargs: Any) -> list[str]:
    """Each case's answer to its own prompt, as the case was labelled.

    A case from Stage 0 carries that answer in ``observed``; only the cases
    that carry none are asked, in one batch. This *reads* the model's answer.
    An analyzer that compares it against a re-ask under a changed prompt needs
    a fresh control from ``model.generate_batch`` instead: the labelled answer
    is the one the FAIL cases were selected on, so a fresh sample beats it by
    regression to the mean alone.
    """
    cases = list(cases)
    answers = ["" if case.observed is None else str(case.observed) for case in cases]
    missing = [i for i, answer in enumerate(answers) if not answer]
    if missing:
        fresh = model.generate_batch([cases[i].inputs for i in missing], **kwargs)
        for i, text in zip(missing, fresh):
            answers[i] = str(text)
    return answers


@dataclass
class Ask:
    """What one case's probe wants generated next: *inputs*, all with *kwargs*.

    Inputs in one ``Ask`` must not depend on each other's answers; a probe that
    needs an answer before it can write the next prompt yields twice.
    """

    inputs: list[Any]
    kwargs: dict[str, Any] = field(default_factory=dict)


_T = TypeVar("_T")
#: A per-case probe: yields each :class:`Ask`, is sent that Ask's answers (one
#: per input, in order), and returns the case's row.
Probe = Generator[Ask, list[Any], _T]


def run_probes(model: "Model", probes: Sequence[Probe[_T]], *, tolerant: bool = False) -> list[_T]:
    """Run one probe per case, batching what they ask for across the cases.

    The probes advance together: every probe's current :class:`Ask` goes to the
    model in one ``generate_batch`` (one per distinct ``kwargs``), each probe is
    resumed with its own answers, and the next round collects what they ask
    next. A probe is ordinary sequential code for one case; the batching is
    here. Results come back in the order of *probes*.

    With ``tolerant`` a failed generation reaches its probe as the exception
    instead of ending the run, for a probe that records it and carries on.
    """
    results: dict[int, _T] = {}
    waiting: dict[int, Ask] = {}

    def advance(index: int, answers: "list[Any] | None") -> None:
        try:
            waiting[index] = next(probes[index]) if answers is None else probes[index].send(answers)
        except StopIteration as done:
            waiting.pop(index, None)
            results[index] = done.value

    for index in range(len(probes)):
        advance(index, None)
    generate = model.try_generate_batch if tolerant else model.generate_batch
    while waiting:
        answers: dict[int, list[Any]] = {index: [] for index in waiting}
        groups: dict[str, list[tuple[int, Any]]] = {}
        for index, ask in waiting.items():
            groups.setdefault(repr(sorted(ask.kwargs.items())), []).extend(
                (index, item) for item in ask.inputs)
        for members in groups.values():
            kwargs = waiting[members[0][0]].kwargs
            outputs = generate([item for _, item in members], **kwargs)
            for (index, _), output in zip(members, outputs):
                answers[index].append(output)
        for index in list(waiting):
            advance(index, answers[index])
    return [results[index] for index in range(len(probes))]


def looped_stack_gap(analyzer: Any, model: Any) -> "str | None":
    """Why white-box *analyzer* (a class or an instance) cannot address *model*'s decoder,
    or ``None``: the model loops over a block of its layers and the analysis does not
    declare ``execution_steps``."""
    if not set(getattr(analyzer, "requires", ()) or ()) & STACK_CAPABILITIES:
        return None
    if getattr(analyzer, "execution_steps", False):
        return None
    choices = getattr(model, "loop_choices", None)
    try:
        looped = bool(choices()) if callable(choices) else False
    except Exception:  # noqa: BLE001 - a model that cannot say is not known to loop
        looped = False
    if not looped:
        return None
    return getattr(analyzer, "looped_stack_reason", "") or (
        "the model loops over a block of its decoder layers and this analysis indexes the "
        "decoder by layer module; it has not been moved to execution steps")


class Analyzer(ABC):
    """Abstract base for every analysis (sklearn-estimator style).

    Class attributes (set by subclasses):
        name:     Registered short name (e.g. ``"attention"``).
        requires: Capabilities the analysed model must provide.

    Example::

        result = AttentionAnalyzer(layer=-1).run(qwen, "The capital of France is")
    """

    name: str = "analyzer"
    requires: frozenset[Capability] = frozenset()
    #: Modalities this analysis applies to; matched against ``model.modalities``.
    #: ``{"text"}`` runs on any text-capable model; ``{"image"}`` only on VLMs.
    applies_to_modalities: frozenset[str] = frozenset({"text"})
    #: True when the analysis reads multi-step agent runs
    #: (:class:`~evalrx.core.case.Trajectory`) rather than single turns.
    #:
    #: A requirement on the DATA, which is why it is not a
    #: :class:`~evalrx.core.capability.Capability`: these analyzers run on
    #: trajectories loaded from disk with ``model=None``, so nothing about the
    #: model can express it. ``requires``/``applies_to_modalities`` therefore let
    #: every one of them match a plain LLM or VLM, and a single-turn QA batch got
    #: offered trajectory analyzers — the ones that built with default args then
    #: ran and reported ``n_trajectories: 0``. Selection gates on this against
    #: the batch actually in hand.
    requires_trajectories: bool = False
    #: True when the analysis explains ONE input: given a batch it reads the
    #: first case and ignores the rest. Fine for ``analyzer.run(model, prompt)``;
    #: on a labelled batch it yields one row, which no PASS-versus-FAIL
    #: statistic can use, so selection does not offer it there.
    single_case: bool = False
    #: Modality slots that must actually be FILLED in the batch for this analysis
    #: to mean anything — the data-shape counterpart of ``applies_to_modalities``.
    #:
    #: ``applies_to_modalities`` is matched against what the MODEL declares, and
    #: the match is an intersection, so one shared member is enough: an audio
    #: model declares ``{"text", "audio"}`` and therefore matches every analyzer
    #: carrying ``"text"``. That is the same hole ``requires_trajectories`` was
    #: added to close, one modality over — the analyzer is selected, runs, reads
    #: an empty slot, and reports a number computed over nothing.
    #:
    #: Empty (the default) means the analysis needs no particular slot filled.
    #: Selection gates this against the slots the batch in hand actually fills.
    requires_modalities: frozenset[str] = frozenset()
    #: True when the analysis addresses the decoder by execution step
    #: (``analyzers/_internals/sites.py``), so it is also correct on a model that loops
    #: over a block of its layers.
    #:
    #: A looped model (Dory, Inkling 2 loop) runs some layer modules several times per
    #: forward: it returns one hidden state and one attention map per layer EXECUTION,
    #: and a hook on a looped layer fires once per pass. An analysis written against
    #: "one module, one depth" would read or edit the wrong executions there and still
    #: report numbers. So the default is closed: on a looped model a white-box analysis
    #: runs only when it sets this (:func:`looped_stack_gap`). It changes nothing on a
    #: plain decoder, where a step is a layer.
    execution_steps: bool = False
    #: For an analysis that stays closed on a looped model because its premise does not hold
    #: there (not because nobody moved it): the reason, reported in place of the generic one.
    looped_stack_reason: str = ""
    #: True when the analysis overwrites the residual stream entering a layer. On an
    #: architecture whose layers read other state besides that hidden state, the write has
    #: to carry that state too. The residual hooks do so for the Inkling 2 layout (block
    #: states, the previous pass's messages: ``analyzers/_internals/carried.py``) and
    #: refuse a layout they do not know, where the write would replace part of what the
    #: layer reads; a host that knows this beforehand reports the analysis as not runnable
    #: instead of failed.
    writes_residual: bool = False
    #: True when the analysis edits or differentiates the decoder's attention weights
    #: through the attention tap (``analyzers/_internals/attn_tap.py``). That needs a
    #: decoder whose token mixing is, at every layer, a softmax attention or a supported
    #: linear-attention mixer; on latent or unverified attention the analysis refuses
    #: (``check_editable_attention``). A host that knows this beforehand reports the
    #: analysis as not runnable instead of failed.
    taps_attention: bool = False
    #: True when the analysis reads or replaces single heads at each token mixer's output
    #: projection (``analyzers/_internals/heads.py``). On a decoder with a mixer whose
    #: output projection is not recognised the analysis refuses (``head_gap``); a host
    #: that knows this beforehand reports it as not runnable instead of failed.
    splits_heads: bool = False
    #: ``metric name -> what it measures, in one plain sentence``.
    #:
    #: The analyzer is the only thing that knows what its own numbers mean, and
    #: without saying so every consumer has to guess from the identifier. The
    #: dashboard guessed by replacing underscores with spaces, which is how a
    #: chart came to be labelled "output chars (answer extraction audit)" and
    #: how six different metrics all truncated to "Did the model g...".
    #:
    #: Write it for someone who has not read this file: say what the number
    #: counts and which direction is bad. Undocumented metrics still work --
    #: they are reported as undocumented rather than dressed up, so the gap is
    #: visible instead of being filled with plausible-looking prose.
    #:
    #: A value may be the sentence alone, or ``(short_label, sentence)`` when the
    #: metric needs a name a chart axis can hold — roughly 24 characters, since
    #: a bar chart's label column is narrow and anything longer is truncated to
    #: an ellipsis that identifies nothing. Without a short label the identifier
    #: is humanized as the fallback, which reads as jargon but at least does not
    #: pretend to be an explanation.
    signal_docs: dict[str, "str | tuple[str, str]"] = {}

    def __init__(self, **params: Any) -> None:
        # Store hyper-parameters sklearn-style for introspection / reproduction.
        self._params: dict[str, Any] = dict(params)
        for key, value in params.items():
            setattr(self, key, value)

    # ------------------------------------------------------------------
    # sklearn-style introspection
    # ------------------------------------------------------------------

    def get_params(self) -> dict[str, Any]:
        """Return the analyzer's hyper-parameters.

        Derived from the concrete subclass's ``__init__`` signature so that
        typed subclasses never silently omit a parameter by forgetting to
        forward it to ``super().__init__``.
        """
        sig = inspect.signature(type(self).__init__)
        typed_params = {
            name
            for name, p in sig.parameters.items()
            if name != "self"
            and p.kind not in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            )
        }
        if typed_params:
            return {name: getattr(self, name) for name in typed_params}
        # No typed params — base **params pattern or zero-param analyzer.
        return dict(self._params)

    def set_params(self, **params: Any) -> "Analyzer":
        """Update hyper-parameters in place and return self (chainable)."""
        self._params.update(params)
        for key, value in params.items():
            setattr(self, key, value)
        return self

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def run(self, model: "Model", data: Any) -> "Result":
        """Validate capabilities, normalise *data*, and run the analysis.

        Args:
            model: Any :class:`~evalrx.core.model.Model`.
            data:  ``str | FailureCase | Inputs | CaseBatch | iterable`` — normalised
                   via :func:`~evalrx.core.case.as_casebatch`.

        Returns:
            A :class:`~evalrx.core.result.Result` (subclass) instance.

        Raises:
            CapabilityError: if *model* lacks a required capability.
        """
        self._check_capabilities(model)
        cases = as_casebatch(data)
        return self._run(model, cases)

    @abstractmethod
    def _run(self, model: "Model", cases: CaseBatch) -> "Result":
        """Subclass hook: perform the analysis over an already-normalised batch."""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def config_gap(self, model: "Model") -> "str | None":
        """Why this analyzer, configured as it is, has nothing to run on *model* although the
        model has every required capability, or ``None``. Known without a forward (a pass
        count the model does not offer, say), so a host asks before it spends anything and
        reports the analysis as not runnable instead of failed. Only asked of a model that
        passed the capability checks."""
        return None

    def _check_capabilities(self, model: "Model") -> None:
        if not self.requires:  # capability-free (e.g. trajectory heuristics) — model may be None
            return
        missing = set(self.requires) - set(getattr(model, "capabilities", frozenset()))
        if missing:
            raise CapabilityError(
                analyzer=self.name,
                model=repr(model),
                missing=missing,
            )
        gap = looped_stack_gap(self, model)
        if gap:
            raise LoopedStackError(analyzer=self.name, model=repr(model), reason=gap)

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({params})"
