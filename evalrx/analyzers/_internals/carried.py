"""Block states and messages: what an Inkling-2-style layer reads besides its hidden state.

On a plain decoder the residual stream entering a layer is everything the rest
of the forward reads at a position, so a patch of that one tensor is a patch of
the position's state. The Inkling 2 stacks keep more than one tensor per
position:

* ``block_states`` — the hidden states that entered the block-boundary layers so
  far. Every layer mixes them with its hidden state (a learned query attends
  over them, position by position) for its attention and its MLP, and the stack
  reads them once more after the last layer. A boundary layer does not add its
  input back to its output: the input lives on only as a block state.
* ``messages`` (looped stack, passes after the first) — read by each layer of
  the looped block from what the previous pass left at the same position: the
  block states it appended and its last hidden state.

The **site state** at an execution step is therefore, per position, the hidden
state, the block states, and in a pass after the first that memory of the
previous pass. :class:`SiteLayout` gives the parts; a site state is laid out
along the last axis as ``[hidden | block 0 | ... | memory blocks | memory hidden]``
so that it is one tensor of shape ``(..., width)``, sliced, stacked and moved
like the hidden state of a plain stack.

A write has to stay written. The model's own loop holds the block states in a
local variable, appends the *unpatched* hidden state after a boundary layer,
and hands that variable to every later layer; replacing a layer's arguments
alone would give one block state two values. :class:`CarrySession` therefore
keeps the block states as the model would carry them had its variable been
written, and passes them to every later reader along the chain of executions
the step belongs to: the rest of its pass (the layers, and the next pass's
message reader), and from the last pass on the layers after the loop and the
final reader. The memory written at a step is what the rest of that pass reads
its messages from.

What a write does not reach, as on Dory: a later pass starts again from the
state before the loop, which is the receiving run's.
"""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator

from evalrx.analyzers._internals.sites import StepClock

BLOCKS, MESSAGES = "block_states", "messages"


@dataclass(frozen=True)
class SiteLayout:
    """The parts of a site state, in the order they lie along its last axis."""

    dim: int
    n_blocks: int = 0      # block states the layer execution reads
    n_memory: int = 0      # vectors of the previous pass its messages are read from (0: no messages)

    @property
    def stream_width(self) -> int:
        """Hidden state and block states: what the pass itself has built."""
        return self.dim * (1 + self.n_blocks)

    @property
    def width(self) -> int:
        return self.dim * (1 + self.n_blocks + self.n_memory)


def write_into(state: Any, index: Any, values: Any, layout: SiteLayout, analyzer: str, step: int) -> None:
    """``state[index] = values`` for values as wide as the site state, or as wide as its
    stream (hidden + block states: the memory is left as it is)."""
    width = int(values.shape[-1])
    values = values.to(device=state.device, dtype=state.dtype)
    if width == layout.width:
        state[index] = values
    elif width == layout.stream_width:
        index = index if isinstance(index, tuple) else (index,)
        state[(*index, slice(0, width))] = values
    else:
        raise ValueError(
            f"{analyzer}: values {width} wide written at step {step}, where the site state is "
            f"{layout.width} wide (hidden {layout.dim}, {layout.n_blocks} block state(s), "
            f"{layout.n_memory} vector(s) of the previous pass). On this architecture a write carries "
            "the whole site state: capture it with carried=True.")


def _position(cls: Any, name: str) -> "int | None":
    """Index of argument *name* among the positional arguments of ``cls.forward`` (after self)."""
    names = [p for p in inspect.signature(cls.forward).parameters if p != "self"]
    return names.index(name) if name in names else None


class BlockCarry:
    """The block-state layout of a stack, step by step (see the module docstring)."""

    def __init__(self, stack: Any) -> None:
        self.stack = stack
        plan, layers = stack.plan, stack.layers
        self.boundary = [bool(layer.is_block_boundary) for layer in layers]
        self.final_reader = stack.parent.final_input
        self.message_reader = getattr(stack.parent, "message_input", None)
        start, end = (plan.loop_start, plan.loop_end) if plan.looped else (len(layers), len(layers))

        def boundaries(lo: int, hi: int) -> int:
            return sum(self.boundary[lo:hi])

        #: block states appended before the loop, and by one pass over it
        self.n_pre, self.n_loop = boundaries(0, start), boundaries(start, end)
        # the next pass reads its messages from the pass's block states after the first, and its last hidden state
        memory = max(0, self.n_loop - 1) + 1
        self.n_blocks: list[int] = []
        self.n_memory: list[int] = []
        for step in plan.steps:
            if step.section == "loop":
                self.n_blocks.append(self.n_pre + boundaries(start, step.layer))
            elif step.section == "output":
                self.n_blocks.append(self.n_pre + self.n_loop + boundaries(end, step.layer))
            else:
                self.n_blocks.append(boundaries(0, step.layer))
            reads_messages = (step.loop_pass or 1) > 1 and _position(type(layers[step.layer]), MESSAGES) is not None
            self.n_memory.append(memory if reads_messages else 0)

    def layout(self, step: int, dim: int) -> SiteLayout:
        return SiteLayout(dim, self.n_blocks[step], self.n_memory[step])

    def session(self, steps: "set[int]", edit: "Callable[[int, Any, SiteLayout], Any]") -> "CarrySession":
        return CarrySession(self, set(steps), edit)


def carried_state(stack: Any) -> "tuple[BlockCarry | None, str | None]":
    """``(carry, gap)`` for *stack*.

    ``(None, None)`` on a stack whose layers read their hidden state only: the
    residual stream is the site state. ``(carry, None)`` on a block-state stack
    this module can write to. ``(None, reason)`` when the layers read state
    this module does not know how to carry, so a write would replace part of
    what they read.
    """
    side = stack.side_state
    if not side:
        return None, None
    parent, layers = stack.parent, stack.layers
    known = (
        BLOCKS in side
        and all(isinstance(getattr(layer, "is_block_boundary", None), bool) for layer in layers)
        and all(_position(type(layer), "hidden_states") == 0 and _position(type(layer), BLOCKS) == 1
                for layer in layers)
        and callable(getattr(parent, "final_input", None))
        and (MESSAGES not in side or callable(getattr(parent, "message_input", None)))
    )
    if not known:
        return None, (f"this decoder's layers also read {list(side)}, in a layout the residual hooks do not "
                      "know how to carry: a write of the hidden state would replace only part of what a layer reads")
    return BlockCarry(stack), None


class CarrySession:
    """Hooks on every layer, the message reader and the final reader, for one ``with`` block.

    ``edit(step, state, layout)`` is called at each of *steps* with the site
    state ``(batch, seq, layout.width)`` and returns ``None`` or the state the
    step is to read instead (a new tensor; gradients flow through it).
    """

    def __init__(self, carry: BlockCarry, steps: "set[int]", edit: Any) -> None:
        self.carry, self.steps, self.edit = carry, steps, edit
        self.stack = carry.stack
        self.clock = StepClock(self.stack.plan, self.stack.parent)
        self._own_call = False
        self._reset()

    def _reset(self, *_: Any) -> None:
        #: the block states as the model would carry them had its variable been written
        #: (a list of ``(batch, seq, dim)``), or ``None`` while they are the model's own
        self.blocks: "list | None" = None
        self.pre_loop: "list | None" = None
        #: ``(blocks, hidden)`` the current pass reads its messages from, or ``None`` = the model's own
        self.memory: "tuple[Any, Any] | None" = None
        #: the arguments of the model's last call of its message reader
        self.seen: "tuple[Any, Any, int] | None" = None

    # -- argument access ------------------------------------------------------------------
    @staticmethod
    def _get(args: tuple, kwargs: dict, name: str, position: "int | None") -> Any:
        if position is not None and position < len(args):
            return args[position]
        return kwargs.get(name)

    @staticmethod
    def _set(args: tuple, kwargs: dict, name: str, position: "int | None", value: Any) -> "tuple[tuple, dict]":
        if position is not None and position < len(args):
            return (*args[:position], value, *args[position + 1:]), kwargs
        return args, {**kwargs, name: value}

    @staticmethod
    def _entries(blocks: Any) -> list:
        return list(blocks.unbind(-2))

    @staticmethod
    def _stacked(entries: list, like: Any) -> Any:
        import torch

        if not entries:
            return like[..., :0, :]
        return torch.stack([e.to(device=like.device, dtype=like.dtype) for e in entries], dim=-2)

    # -- hooks ----------------------------------------------------------------------------
    def _on_messages(self, module: Any, args: tuple, kwargs: dict) -> None:
        if not self._own_call:
            self.seen = (args[0], args[1], int(args[2]))

    def _on_final(self, module: Any, args: tuple, kwargs: dict) -> Any:
        if self.blocks is None:
            return None
        given = self._get(args, kwargs, BLOCKS, 0)
        self._check(len(self.blocks), given, "the final reader")
        return self._set(args, kwargs, BLOCKS, 0, self._stacked(self.blocks, given))

    def _check(self, expected: int, given: Any, where: str) -> None:
        if given is None or given.shape[-2] != expected:
            got = None if given is None else given.shape[-2]
            raise RuntimeError(
                f"{where} was called with {got} block state(s) where the residual hooks expect {expected}: "
                "this stack does not carry its block states the way evalrx.analyzers._internals.carried "
                "assumes, so a write cannot be kept consistent")

    def _on_layer(self, layer: int, args: tuple, kwargs: dict) -> Any:
        import torch

        carry, plan = self.carry, self.stack.plan
        step = self.clock.tick(layer)
        here = plan.steps[step]
        cls = type(self.stack.layers[layer])
        at_messages = _position(cls, MESSAGES)
        hidden, given = self._get(args, kwargs, "hidden_states", 0), self._get(args, kwargs, BLOCKS, 1)
        self._check(carry.n_blocks[step], given, f"layer execution {here.label}")

        if plan.looped and layer == plan.loop_start:
            if here.loop_pass == 1:
                self.pre_loop = self.blocks
            else:                    # the pass starts again from the state before the loop
                ended, self.blocks, self.memory = self.blocks, self.pre_loop, None
                if ended is not None:
                    # the model reads its messages from its own block states; the pass ended on these
                    self.memory = (self._stacked(ended[carry.n_pre + 1:], self.seen[0]), self.seen[1])  # type: ignore[index]

        if self.blocks is not None and len(self.blocks) != carry.n_blocks[step]:
            raise RuntimeError(f"the residual hooks hold {len(self.blocks)} block state(s) entering {here.label}, "
                               f"where the layer reads {carry.n_blocks[step]}")
        has_memory = carry.n_memory[step] > 0
        if has_memory and (self.seen is None or self.seen[2] != layer - plan.loop_start):
            raise RuntimeError(f"layer execution {here.label} takes messages, but the model's message reader "
                               "was not called for it just before")
        changed = self.blocks is not None
        entries = self.blocks if self.blocks is not None else self._entries(given)
        if step in self.steps:
            dim = hidden.shape[-1]
            layout = carry.layout(step, dim)
            parts = [hidden, *entries]
            if has_memory:
                memory_blocks, memory_hidden = self.memory if self.memory is not None else self.seen[:2]  # type: ignore[index]
                parts += [*self._entries(memory_blocks), memory_hidden]
            state = torch.cat([p.to(device=hidden.device, dtype=hidden.dtype) for p in parts], dim=-1)
            if state.shape[-1] != layout.width:
                raise RuntimeError(f"the site state at {here.label} is {state.shape[-1]} wide, expected {layout.width}")
            new = self.edit(step, state, layout)
            if new is not None:
                pieces = [piece.contiguous() for piece in new.split(dim, dim=-1)]
                hidden, entries = pieces[0], pieces[1:1 + layout.n_blocks]
                if has_memory:
                    rest = pieces[1 + layout.n_blocks:]
                    self.memory = (self._stacked(rest[:-1], self.seen[0]), rest[-1])  # type: ignore[index]
                changed = True
                args, kwargs = self._set(args, kwargs, "hidden_states", 0, hidden)
        if changed:
            args, kwargs = self._set(args, kwargs, BLOCKS, 1, self._stacked(entries, given))
            # what the model's loop appends after a boundary layer is the hidden state it holds
            self.blocks = [*entries, hidden] if carry.boundary[layer] else list(entries)
        if has_memory and self.memory is not None:
            assert carry.message_reader is not None      # a step with memory is a layer that takes messages
            self._own_call = True
            try:
                messages = carry.message_reader(self.memory[0], self.memory[1], layer - plan.loop_start)
            finally:
                self._own_call = False
            args, kwargs = self._set(args, kwargs, MESSAGES, at_messages, messages)
            changed = True
        return (args, kwargs) if changed else None

    @contextmanager
    def installed(self) -> Iterator[None]:
        carry = self.carry

        def layer_hook(layer: int) -> Any:
            return lambda module, args, kwargs: self._on_layer(layer, args, kwargs)

        handles = [self.stack.parent.register_forward_pre_hook(self._reset, with_kwargs=True)]
        handles += [module.register_forward_pre_hook(layer_hook(layer), with_kwargs=True)
                    for layer, module in enumerate(self.stack.layers)]
        handles.append(carry.final_reader.register_forward_pre_hook(self._on_final, with_kwargs=True))
        if carry.message_reader is not None:
            handles.append(carry.message_reader.register_forward_pre_hook(self._on_messages, with_kwargs=True))
        self._reset()
        try:
            with self.clock:
                yield
        finally:
            for handle in handles:
                handle.remove()
