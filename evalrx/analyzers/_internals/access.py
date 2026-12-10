"""Reach the live module behind a white-box handle, and the positions to act on.

Only the ``hf_local`` backend holds a torch module (``model._loaded`` lazily
loads and returns ``(module, processor)``). Everything that needs one goes
through :func:`torch_module`, so an API or fake model fails with one clear
message instead of an ``AttributeError`` three calls deep.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from evalrx.analyzers._internals.sites import ExecutionPlan, execution_plan

if TYPE_CHECKING:
    from evalrx.core.model import Model, Trace

#: Arguments of a decoder layer's ``forward`` that carry state besides the hidden state it
#: is called with (Inkling 2: the block states every layer attends over, the previous
#: pass's messages). Overwriting the hidden state alone then replaces part of what the
#: layer reads.
SIDE_STATE_ARGS = ("block_states", "messages")

#: Architectures the write-side analyzers can edit. ``standard``: every decoder
#: layer is a dense token×token softmax that the registered attention function
#: sees in full. ``hybrid_sparse`` (Qwen3.5, Qwen3-Next): softmax layers plus
#: gated-delta-rule linear-attention layers, which ``linear_mix`` edits — but
#: only when EVERY layer is one of the two kinds (checked per stack by
#: :attr:`DecoderStack.editable`; a Mamba mixer is neither). Latent /
#: unverified attention is not a plain token matrix and stays refused.
_EDITABLE_SEMANTICS = frozenset({"standard", "hybrid_sparse"})


def torch_module(model: "Model", analyzer: str = "this analyzer") -> Any:
    """The ``torch.nn.Module`` behind *model*; ``ValueError`` when there is none."""
    import torch.nn as nn

    loaded = getattr(model, "_loaded", None)  # HFLocalModel: lazy-loads on access
    module = loaded[0] if isinstance(loaded, tuple) else loaded
    if not isinstance(module, nn.Module):
        raise ValueError(
            f"{analyzer} edits or differentiates the forward pass, so it needs a local "
            f"white-box model (hf_local); {type(model).__name__} exposes no torch module."
        )
    return module


@contextmanager
def weights_as_constants(model: "Model", analyzer: str = "this analyzer") -> Iterator[None]:
    """Take *model*'s weights out of the autograd graph while active.

    A gradient pass (``CaptureSpec(with_grad=True)``) records every operation on a tensor
    that requires grad, and a loaded model's weights all do: the graph starts at the first
    layer, whatever the analyzer differentiates towards. On Qwen3.6-35B-A3B that was 18 MB
    a prompt token, and a prompt of 700 tokens no longer fit beside the weights on an 80 GB
    card. Inside this block no weight requires grad, so the graph starts at the state a hook
    makes a leaf of (``residual_hooks(keep_grad=True)``): the layers below it run as under
    ``no_grad`` and the ones above keep what the gradient towards that state needs (7.7 MB
    a token from the middle layer). The logits and that gradient are unchanged.

    Only for a pass that differentiates towards such a leaf, on a stack where the layer is
    the state's only reader. A tensor that requires grad because the weights do
    (``generic_attention``'s attention probabilities) has no graph in here. Where layers
    read side state (:data:`SIDE_STATE_ARGS`) a state can reach later layers past its own,
    and the leaf loses that way: on the tiny Inkling 2 loop stack the gradient differs at
    every execution of a block's first layer (``is_block_boundary``: the state entering it
    is handed on as side state) and at no other. Every weight's flag is put back on exit,
    also on an error; a weight that did not require grad is left alone.
    """
    weights = [p for p in torch_module(model, analyzer).parameters() if p.requires_grad]
    for p in weights:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p in weights:
            p.requires_grad_(True)


def tokenizer_of(model: "Model") -> Any:
    """The tokenizer behind a local handle, or ``None``."""
    loaded = getattr(model, "_loaded", None)
    if not isinstance(loaded, tuple) or len(loaded) < 2 or loaded[1] is None:
        return None
    processor = loaded[1]
    return getattr(processor, "tokenizer", processor)


def check_editable_attention(model: "Model", analyzer: str, stack: "DecoderStack | None" = None) -> None:
    """Refuse architectures whose token mixing cannot be edited layer by layer.

    The spec's declared semantics are checked first; with *stack*, every layer
    must also be a softmax attention or a supported linear-attention mixer, so
    an edit never silently skips a layer.
    """
    spec = getattr(model, "spec", None)
    semantics = getattr(getattr(spec, "attn_semantics", None), "value", None)
    if semantics is not None and semantics not in _EDITABLE_SEMANTICS:
        raise ValueError(
            f"{analyzer} needs softmax or gated-delta-rule decoder attention; "
            f"{getattr(spec, 'key', '?')} declares attn_semantics={semantics!r}, where an "
            "attention edit would not act on a token matrix (latent / unverified attention)."
        )
    if stack is not None and not stack.editable:
        bad = [i for i, kind in enumerate(stack.kinds) if kind is None]
        raise ValueError(
            f"{analyzer}: decoder layers {bad[:8]} have neither softmax attention nor a "
            "supported linear-attention mixer, so an edit would skip them."
        )
    if stack is not None and stack.plan.looped and stack.n_linear:
        raise ValueError(f"{analyzer}: the linear-attention edit counts one call per layer and "
                         "this stack loops over its layers")


def is_delta_rule_mixer(module: Any) -> bool:
    """A gated-delta-rule linear-attention mixer (Qwen3.5 / Qwen3-Next GatedDeltaNet).

    Recognised by the delta-rule kernel and per-head output projection. Older
    transformers exposes ``chunk_gated_delta_rule`` on each instance; newer
    versions call ``torch_chunk_gated_delta_rule`` in the modeling module.
    """
    return (
        module is not None
        and (callable(getattr(module, "chunk_gated_delta_rule", None))
             or callable(getattr(sys.modules.get(type(module).__module__),
                                 "torch_chunk_gated_delta_rule", None)))
        and hasattr(getattr(module, "out_proj", None), "weight")
        and getattr(module, "head_v_dim", None) is not None
    )


@dataclass
class DecoderStack:
    """The language decoder's layers, their token mixers, their owner, and the order
    they run in.

    ``attn[i]`` is the softmax self-attention module or ``None``; ``linear[i]``
    the gated-delta-rule mixer or ``None``; ``kinds[i]`` is ``"softmax"``,
    ``"linear"`` or ``None`` (a mixer none of the edits understand). These lists
    are indexed by layer MODULE.

    Reads and edits are addressed by execution STEP (:mod:`.sites`): ``plan``
    lists the layer executions of one forward, ``n_steps`` of them, and
    ``step_attn`` / ``step_kinds`` are the per-module lists laid out by step. On
    a plain stack a step is a layer and ``n_steps == n_layers``; a looped stack
    has more steps than modules.
    """

    layers: Any          # nn.ModuleList
    path: str            # dotted path of ``layers`` inside the module
    attn: list           # per layer: softmax attention submodule or None
    parent: Any          # module owning ``layers`` (the text model)
    linear: list = field(default_factory=list)  # per layer: delta-rule mixer or None
    plan: ExecutionPlan = None  # type: ignore[assignment]  # None -> a plain stack: every layer once

    def __post_init__(self) -> None:
        if not self.linear:
            self.linear = [None] * len(self.attn)
        if self.plan is None:
            self.plan = ExecutionPlan(len(self.layers))

    @property
    def n_layers(self) -> int:
        """Layer modules. A depth, a band or a readout position counts steps: ``n_steps``."""
        return len(self.layers)

    @property
    def n_steps(self) -> int:
        """Layer executions of one forward."""
        return self.plan.n_steps

    @property
    def step_attn(self) -> list:
        """Per step: the softmax attention module that runs there, or ``None``."""
        return [self.attn[s.layer] for s in self.plan.steps]

    @property
    def step_kinds(self) -> "list[str | None]":
        kinds = self.kinds
        return [kinds[s.layer] for s in self.plan.steps]

    @property
    def n_softmax_steps(self) -> int:
        """Executions of a softmax attention in one forward."""
        return sum(a is not None for a in self.step_attn)

    @property
    def side_state(self) -> "tuple[str, ...]":
        """State a layer reads besides its hidden-state argument (:data:`SIDE_STATE_ARGS`)."""
        import inspect

        found: list[str] = []
        for cls in {type(layer) for layer in self.layers}:
            params = inspect.signature(cls.forward).parameters
            found += [name for name in SIDE_STATE_ARGS if name in params and name not in found]
        return tuple(name for name in SIDE_STATE_ARGS if name in found)

    @property
    def kinds(self) -> "list[str | None]":
        return ["softmax" if a is not None else "linear" if m is not None else None
                for a, m in zip(self.attn, self.linear)]

    @property
    def mixers(self) -> list:
        """Per layer: the token mixer (softmax or linear), or ``None``."""
        return [a if a is not None else m for a, m in zip(self.attn, self.linear)]

    @property
    def fully_attentional(self) -> bool:
        return all(a is not None for a in self.attn)

    @property
    def editable(self) -> bool:
        """Every layer is a softmax attention or a supported linear mixer."""
        return all(kind is not None for kind in self.kinds)

    @property
    def n_softmax(self) -> int:
        return sum(a is not None for a in self.attn)

    @property
    def n_linear(self) -> int:
        return sum(m is not None for m in self.linear)


def decoder_stack(module: Any) -> DecoderStack:
    """Discover the decoder stack at runtime (never a hard-coded module path)."""
    from evalrx.models.backends.hf.discover import find_decoder_layers, resolve

    layers, path = find_decoder_layers(module)
    parent = module if "." not in path else resolve(module, path.rsplit(".", 1)[0])
    attn = [getattr(layer, "self_attn", None) for layer in layers]
    linear = [None if a is not None else (lambda m: m if is_delta_rule_mixer(m) else None)(
        getattr(layer, "linear_attn", None)) for layer, a in zip(layers, attn)]
    return DecoderStack(layers=layers, path=path, attn=attn, parent=parent, linear=linear,
                        plan=execution_plan(module, len(layers)))


def layer_points(n_layers: int, n_points: int) -> list[int]:
    """``n_points`` layer indices spread evenly over ``[0, n_layers)`` (all when fewer)."""
    if n_points <= 0 or n_points >= n_layers:
        return list(range(n_layers))
    step = (n_layers - 1) / (n_points - 1) if n_points > 1 else 0
    return sorted({int(round(i * step)) for i in range(n_points)})


def media_positions(trace: "Trace") -> "tuple[str, list[int]]":
    """``(slot, positions)`` of the media placeholder tokens in *trace*.

    Image/video tokens come from the TokenTypeMap (falling back to the
    ``image_token_mask`` extra); audio from ``audio_token_mask``. Returns
    ``("", [])`` when the sequence holds no media tokens.
    """
    ttm = getattr(trace, "token_type_map", None)
    if ttm is not None and getattr(ttm, "image_pos", None):
        return "image", list(ttm.image_pos)
    extras = getattr(trace, "extras", None) or {}
    for slot, key in (("image", "image_token_mask"), ("audio", "audio_token_mask")):
        mask = extras.get(key)
        if mask is not None:
            positions = [int(i) for i in mask.nonzero().flatten().tolist()]
            if positions:
                return slot, positions
    return "", []
