"""Capability vocabulary — the contract between models and analyzers.

A *model* declares the capabilities it **provides** (e.g. a local Qwen exposes
``ATTENTION`` and ``HIDDEN_STATES``; an API model provides only ``GENERATE``).
An *analyzer* declares the capabilities it **requires**.  The registry matches
the two, so an agent can ask "what can I run on this model?" without touching
any model internals.
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from enum import Enum


class Capability(str, Enum):
    """What a model can expose to analyzers.

    Inherits from ``str`` so values are JSON-serialisable and print cleanly,
    which matters when results are handed to an LLM agent.
    """

    GENERATE = "generate"           # produce text output
    TOOL_CALLS = "tool_calls"       # emit/consume tool calls (agent mode)
    LOGPROBS = "logprobs"           # token logprobs, when the API actually exposes them
    LOGITS = "logits"               # full next-token logit tensor (white-box forward)
    ATTENTION = "attention"         # per-layer, per-head attention weights
    HIDDEN_STATES = "hidden_states" # per-layer residual-stream activations
    EMBEDDINGS = "embeddings"       # input/output embedding vectors
    ACTIVATIONS = "activations"     # arbitrary hooked module activations
    GRADIENTS = "gradients"         # input/parameter gradients (saliency)
    #: A looped model whose number of passes over the shared block can be set per
    #: call (``Model.at_loop_passes``): the same weights answer with less or more
    #: computation per token.
    LOOP_PASSES = "loop_passes"
    #: A mixture-of-experts decoder whose routing can be read: which experts each layer
    #: execution sent each token to (``analyzers/_internals/routing.py``).
    ROUTING = "routing"

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Capability.{self.name}"


#: Capabilities through which an analysis reads or edits the decoder layer by layer.
STACK_CAPABILITIES = frozenset({Capability.ATTENTION, Capability.HIDDEN_STATES, Capability.LOGITS,
                                Capability.GRADIENTS, Capability.ROUTING})


class CapabilityError(RuntimeError):
    """Raised when an analyzer is run on a model that lacks required capabilities."""

    def __init__(
        self,
        analyzer: str,
        model: str,
        missing: AbstractSet[Capability],
    ) -> None:
        self.analyzer = analyzer
        self.model = model
        self.missing = missing
        missing_names = sorted(c.value for c in missing)
        super().__init__(
            f"Analyzer '{analyzer}' cannot run on model '{model}': "
            f"missing capabilities {missing_names}. "
            f"This analysis requires a model that provides them "
            f"(typically a white-box / locally-deployed model)."
        )


class LoopedStackError(CapabilityError):
    """Raised when a white-box analysis that indexes the decoder by layer module is run on
    a model that loops over a block of its layers (see ``Analyzer.execution_steps``)."""

    def __init__(self, analyzer: str, model: str, reason: str) -> None:
        RuntimeError.__init__(self, f"Analyzer '{analyzer}' cannot run on model '{model}': {reason}.")
        self.analyzer = analyzer
        self.model = model
        self.missing = frozenset()
        self.reason = reason
