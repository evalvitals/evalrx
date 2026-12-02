"""Model — the abstract contract every analyzable model implements.

The key design move: a model exposes **one** rich forward pass,
``forward(inputs, capture={...}) -> Trace``, where ``capture`` names the
internals to record (attention, hidden states, …).  Analyzers consume the
``Trace``, not the model's framework-specific guts.  This decouples "run the
model and grab internals" from "interpret the internals", so one model serves
every compatible analyzer and one analyzer works across every compatible model.

The hybrid convenience API (``model.call_attention(prompt)``) is provided here
by ``__getattr__``: it resolves ``attention`` in the analyzer registry, checks
the model supports it, and delegates to ``AttentionAnalyzer().run(self, ...)``.
No mixins, no per-model wiring — the shim is derived from capabilities.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Protocol, TypeVar

from evalrx.core.capability import Capability

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    import torch

    from evalrx.core.tokentype import TokenTypeMap
    from evalrx.core.tool import ChatTurn

_R = TypeVar("_R")


@dataclass
class CaptureSpec:
    """Optional knobs that bound what ``forward`` records, to control memory.

    Capturing every layer/head of attention for a long sequence is O(L^2) and
    can be tens of GB.  A backend that honours this spec captures only the
    requested layers/heads and can keep tensors off the CPU.  ``None`` fields
    mean "everything" (the simple default).  Backends that don't support
    sub-selection ignore it — the ``capture`` set alone still works.
    """

    layers: "list[int] | None" = None    # which decoder layers to keep (None = all)
    heads: "list[int] | None" = None     # which attention heads to keep (None = all)
    to_cpu: bool = True                   # move captured tensors to CPU (frees GPU mem)
    with_grad: bool = False               # keep the graph for GRADIENTS (else no_grad)
    # with_grad: also keep the media encoders' graph (gradients towards pixels or audio). Off, their
    # outputs enter the decoder as constants: a vision tower's attention over a 6000-patch image
    # kept for backward is tens of GB, and the decoder analyzers never differentiate through it.
    media_grad: bool = False


@dataclass
class TokenLogprob:
    """Logprob of one output token (+ optional top-k alternatives).

    The black-box uncertainty primitive: retrievable from an API that returns
    ``logprobs`` (OpenAI) — no model internals needed.
    """

    token: str
    logprob: float
    top: dict[str, float] = field(default_factory=dict)  # token -> logprob (top-k alternatives)


@dataclass
class Trace:
    """Captured internals from a single forward pass.

    Only the fields named in the ``capture`` set are populated; the rest stay
    ``None``.  ``provided`` records what was actually captured.
    """

    tokens: list[str]
    token_ids: list[int]
    provided: set[Capability] = field(default_factory=set)
    attentions: "list[torch.Tensor] | None" = None      # per layer: (heads, seq, seq)
    hidden_states: "list[torch.Tensor] | None" = None    # per layer: (seq, dim)
    logits: "torch.Tensor | None" = None                 # (seq, vocab)
    token_type_map: "TokenTypeMap | None" = None         # VLM: image-token positions + patch grid
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def seq_len(self) -> int:
        return len(self.tokens)

    def require(self, capability: Capability) -> Any:
        """Return the field for *capability*, raising if it wasn't captured."""
        attr = {
            Capability.ATTENTION: "attentions",
            Capability.HIDDEN_STATES: "hidden_states",
            Capability.LOGITS: "logits",
        }.get(capability)
        value = getattr(self, attr) if attr else None
        if value is None:
            raise ValueError(
                f"Trace does not contain {capability.value!r}. "
                f"Was it included in the forward(capture=...) set? "
                f"Captured: {sorted(c.value for c in self.provided)}"
            )
        return value


class Judge(Protocol):
    """A model a stage asks to read and write text — its judge.

    Every :class:`Model` qualifies; so do the CLI-backed judges in
    :mod:`evalrx.agent_runtime.judges`, which can do nothing else.
    """

    capabilities: frozenset[Capability]

    def generate(self, inputs: Any, **kwargs: Any) -> str: ...


class Model(ABC):
    """Abstract base for every analyzable model.

    Subclasses must:
      1. set the ``capabilities`` class attribute,
      2. implement :meth:`generate` and :meth:`forward`.

    They get ``call_<analyzer>(data, **kwargs)`` for free via :meth:`__getattr__`.
    """

    #: Capabilities this model provides. Override in subclasses.
    capabilities: frozenset[Capability] = frozenset()

    #: Modalities this model handles (e.g. {"text"}, {"text","image"}). Analyzers
    #: declare ``applies_to_modalities`` and are matched against this.
    modalities: frozenset[str] = frozenset({"text"})
    #: How many :meth:`generate` calls :meth:`generate_batch` runs at once. 1
    #: for a model that computes in this process; a model whose ``generate`` is
    #: a network request sets its number of requests in flight.
    concurrency: int = 1

    def unembed_weight(self):
        """Optional: the unembedding matrix ``(vocab, dim)`` for logit-lens analyzers.

        Returns ``None`` unless a white-box backend exposes it.
        """
        return None

    @abstractmethod
    def generate(self, inputs: Any, **kwargs) -> str:
        """Produce a text response for *inputs* (a prompt or :class:`Inputs`)."""

    def generate_batch(self, inputs: Sequence[Any], **kwargs: Any) -> list[str]:
        """Text for each of *inputs*, in the same order.

        The call to use for several independent questions. A backend answers
        it the fastest way it has — padded batches (``hf_local``), an engine's
        own batching (``vllm_offline``). The default here calls
        :meth:`generate` for each input, :attr:`concurrency` at a time.
        """
        return self._each(lambda item: self.generate(item, **kwargs), inputs)

    def try_generate_batch(self, inputs: Sequence[Any], **kwargs: Any) -> "list[str | Exception]":
        """:meth:`generate_batch` that returns an input's error in its place.

        For callers that must keep every other answer when one input fails. A
        backend with a real batch call gets it tried first, and each input is
        asked on its own only if that raises.
        """
        if type(self).generate_batch is not Model.generate_batch:
            try:
                return list(self.generate_batch(inputs, **kwargs))
            except Exception:  # noqa: BLE001 - find which input it was
                pass
        return self._each(lambda item: self._generate_or_error(item, kwargs), inputs)

    def _each(self, ask: "Callable[[Any], _R]", inputs: Sequence[Any]) -> "list[_R]":
        workers = min(len(inputs), max(1, int(self.concurrency)))
        if workers < 2:
            return [ask(item) for item in inputs]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(ask, inputs))

    def _generate_or_error(self, item: Any, kwargs: dict[str, Any]) -> "str | Exception":
        try:
            return self.generate(item, **kwargs)
        except Exception as exc:  # noqa: BLE001 - the caller reads it
            return exc

    @abstractmethod
    def forward(
        self,
        inputs: Any,
        capture: set[Capability],
        spec: "CaptureSpec | None" = None,
    ) -> Trace:
        """Run one forward pass, capturing the requested internals into a :class:`Trace`.

        ``capture`` names *what* to record; the optional ``spec`` bounds *how
        much* (layers/heads/device) for memory control.  Backends free to ignore
        ``spec`` when they cannot sub-select.
        """


    def chat(self, messages: list, tools: "list | None" = None) -> "ChatTurn":
        """One tool-aware turn for agent mode (the ``Agent`` loop calls this).

        Returns a :class:`~evalrx.core.tool.ChatTurn` (assistant text + any
        native tool_calls).  Only tool-capable handles override this; the default
        signals that this model cannot drive an agent loop.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement chat(); it is not TOOL_CALLS-capable."
        )

    def logprobs(self, inputs: Any, **kwargs) -> "list[TokenLogprob]":
        """Generate and return per-output-token logprobs (the LOGPROBS capability).

        Black-box-feasible (OpenAI-style ``logprobs``).  Only LOGPROBS-capable
        handles override this.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement logprobs(); it is not LOGPROBS-capable."
        )

    def logprobs_batch(self, inputs: Sequence[Any], **kwargs: Any) -> "list[list[TokenLogprob]]":
        """:meth:`logprobs` for each of *inputs*, in the same order.

        The default calls :meth:`logprobs` for each input, :attr:`concurrency`
        at a time; ``hf_local`` runs padded batches.
        """
        return self._each(lambda item: self.logprobs(item, **kwargs), inputs)

    # ------------------------------------------------------------------
    # Looped models (the LOOP_PASSES capability)
    # ------------------------------------------------------------------

    def loop_passes(self) -> "int | None":
        """How many passes over its looped block this model runs now (``None``: not looped)."""
        return None

    def loop_choices(self) -> tuple[int, ...]:
        """The pass counts this model may run with (empty: not looped)."""
        return ()

    def at_loop_passes(self, passes: int) -> "AbstractContextManager[None]":
        """Context manager: every call inside it runs *passes* passes; the count in force
        before is restored on exit. Only LOOP_PASSES-capable handles override this."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement at_loop_passes(); it is not LOOP_PASSES-capable."
        )

    # ------------------------------------------------------------------
    # Capability checks
    # ------------------------------------------------------------------

    def supports(self, required: frozenset[Capability] | set[Capability]) -> bool:
        """True iff this model provides every capability in *required*."""
        return set(required).issubset(self.capabilities)

    # ------------------------------------------------------------------
    # Hybrid convenience shim:  model.call_<analyzer>(data, **kwargs)
    # ------------------------------------------------------------------

    def __getattr__(self, attr: str) -> Callable[..., Any]:
        # __getattr__ only fires for attributes not found normally, so this
        # never shadows real methods/fields.
        if attr.startswith("call_"):
            analyzer_name = attr[len("call_"):]
            from evalrx.core.registry import registry

            if registry.analyzers.has(analyzer_name):
                analyzer_cls = registry.analyzers.get(analyzer_name)

                def _shim(data: Any, **kwargs) -> Any:
                    return analyzer_cls(**kwargs).run(self, data)

                _shim.__name__ = attr
                _shim.__doc__ = (
                    f"Convenience shim → {analyzer_cls.__name__}(**kwargs).run(self, data). "
                    f"Auto-derived from capabilities + registry."
                )
                return _shim

        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {attr!r}"
        )
