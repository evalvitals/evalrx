"""Read or overwrite the residual stream ENTERING a layer execution.

The patch site is a forward pre-hook on a decoder layer: the hidden state the
layer is about to read. Hooking layer INPUTS rather than outputs is deliberate.
Qwen3-VL ("DeepStack") adds visual features to the hidden state between the
first few layers, outside any layer, and Dory adds its input section's output
back in before each pass of its looped block. A value written into a layer's
OUTPUT would then get the receiving run's own addition on top; a value written
into the next layer's INPUT is exactly what that layer reads.

Sites are execution steps (:mod:`.sites`): step ``s`` is the ``s``-th layer
execution of a forward. On a plain stack that is layer ``s``. On a looped stack
a layer of the block has one step per pass, and the hook on its module acts on
the call whose step was asked for.

Site ``0`` is the embedding output after the media features were merged in.

On a stack whose layers read other state besides the hidden state they are
called with (Inkling 2: the block states, and in a looped block the previous
pass's messages) the site is all of it, one tensor per position
(:mod:`.carried`): ``carried=True`` captures that site state instead of the
hidden state alone, and a write takes such a state and stays written for the
layers that read the same block states later. On a plain stack the site state
is the hidden state and ``carried`` changes nothing. A layout of side state
:mod:`.carried` does not know is captured from but not written to.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Mapping, Sequence

from evalrx.analyzers._internals.access import DecoderStack, decoder_stack, torch_module
from evalrx.analyzers._internals.carried import BlockCarry, SiteLayout, carried_state, write_into
from evalrx.analyzers._internals.sites import StepClock

if TYPE_CHECKING:
    from evalrx.core.model import Model


@dataclass
class ResidualSession:
    """``captured[step]`` — ``(len(positions), dim)``; the full ``(1, seq, dim)``
    hidden state, graph attached, when the hooks ran with ``keep_grad``."""

    captured: "dict[int, Any]" = field(default_factory=dict)


def _check_steps(stack: DecoderStack, steps: Iterable[int], analyzer: str) -> None:
    for idx in steps:
        if not 0 <= idx < stack.n_steps:
            raise ValueError(f"{analyzer}: step {idx} outside [0, {stack.n_steps})")


def _carry_for(stack: DecoderStack, analyzer: str, *, needed: bool) -> "BlockCarry | None":
    """The block-state carry of *stack* when the hooks have to act on whole site states
    (*needed*: a write, or a ``carried`` capture); ``None`` when the hidden state is the site."""
    if not needed:
        return None
    carry, gap = carried_state(stack)
    if gap:
        raise ValueError(f"{analyzer}: {gap}. Captures of the hidden state work; writes are refused.")
    return carry


@contextmanager
def _step_hooks(stack: DecoderStack, steps: Iterable[int], act: Any) -> Iterator[None]:
    """Pre-hooks on the modules behind *steps*; ``act(step, args, kwargs)`` runs on the calls
    that are one of them and returns ``None`` or the ``(args, kwargs)`` to call the layer with."""
    wanted = set(steps)
    clock = StepClock(stack.plan, stack.parent)

    def make_hook(layer: int):
        def hook(mod, args, kwargs):
            step = clock.tick(layer)
            return act(step, args, kwargs) if step in wanted else None

        return hook

    layers = sorted({stack.plan.layer_of(step) for step in wanted})
    handles = [stack.layers[layer].register_forward_pre_hook(make_hook(layer), with_kwargs=True)
               for layer in layers]
    try:
        with clock:
            yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def _site_hooks(stack: DecoderStack, carry: "BlockCarry | None", steps: Iterable[int], edit: Any,
                analyzer: str) -> Iterator[None]:
    """Run ``edit(step, state, layout)`` on the site state entering each of *steps*; it returns
    ``None`` or the state the step is to read. Without *carry* the site state is the hidden
    state the layer is called with."""
    if carry is not None:
        with carry.session(set(steps), edit).installed():
            yield
        return

    def act(step: int, args: Any, kwargs: Any) -> Any:
        hidden = _hidden_of(args, kwargs, analyzer, step)
        new = edit(step, hidden, SiteLayout(int(hidden.shape[-1])))
        return _with_hidden(new, args, kwargs) if new is not None else None

    with _step_hooks(stack, steps, act):
        yield


def _hidden_of(args: Any, kwargs: Any, analyzer: str, step: int) -> Any:
    if args:
        return args[0]
    if "hidden_states" in kwargs:
        return kwargs["hidden_states"]
    raise RuntimeError(  # pragma: no cover - no decoder layer we support calls it this way
        f"{analyzer}: cannot find the hidden state passed to the layer at step {step}")


def _with_hidden(hidden: Any, args: Any, kwargs: Any) -> Any:
    if args:
        return (hidden, *args[1:]), kwargs
    return args, {**kwargs, "hidden_states": hidden}


@contextmanager
def residual_hooks(
    model: "Model",
    *,
    capture: "Mapping[int, Sequence[int] | None] | None" = None,
    replace: "Mapping[int, tuple[Sequence[int], Any]] | None" = None,
    keep_grad: bool = False,
    carried: bool = False,
    analyzer: str = "residual hooks",
) -> Iterator[ResidualSession]:
    """Install pre-hooks on decoder layers for the duration of the block.

    Args:
        capture:   ``{step: positions}`` — record ``state[0, positions]``
                   (``None`` = every position), detached and cloned.
        replace:   ``{step: (positions, values)}`` — overwrite
                   ``state[0, positions]`` with ``values`` (``(n, width)``).
                   Replacement happens before capture at the same step.
        keep_grad: record the whole state tensor un-detached instead, so a
                   caller can ``torch.autograd.grad`` a target with respect to it.
                   Under grad mode a state that does not require grad (frozen
                   weights upstream) is made a leaf that does — nothing upstream
                   needed a gradient, so no path is cut.
        carried:   capture the site state — the hidden state and whatever else the
                   layer reads at a position (:mod:`.carried`) — where the default
                   captures the hidden state. Use it for a state that is written
                   back. The same thing on a plain stack.

    ``state`` is the hidden state ``(1, seq, dim)`` entering the step; on a
    block-state stack a written state, and a ``carried`` capture, is the site
    state ``(1, seq, width)``.
    """
    import torch

    module = torch_module(model, analyzer)
    stack = decoder_stack(module)
    capture = dict(capture or {})
    replace = dict(replace or {})
    _check_steps(stack, (*capture, *replace), analyzer)
    carry = _carry_for(stack, analyzer, needed=bool(replace) or (carried and bool(capture)))
    session = ResidualSession()

    def edit(idx: int, state: Any, layout: SiteLayout) -> Any:
        if state.dim() != 3 or state.shape[0] != 1:
            raise RuntimeError(f"{analyzer}: expected a (1, seq, dim) hidden state, got "
                               f"{tuple(state.shape)}")
        changed = False
        if idx in replace:
            positions, values = replace[idx]
            state = state.clone()
            write_into(state, (0, list(positions)), values, layout, analyzer, idx)
            changed = True
        if idx in capture:
            if keep_grad:
                if torch.is_grad_enabled() and not state.requires_grad:
                    state = state.detach().requires_grad_(True)
                # the step reads the recorded tensor itself (a site state is assembled from its
                # parts, so the parts the layer was called with are not the recorded tensor)
                changed = True
                session.captured[idx] = state
            else:
                keep = capture[idx]
                sel = state[0] if keep is None else state[0, list(keep)]
                session.captured[idx] = sel.detach().clone()
        return state if changed else None

    with _site_hooks(stack, carry, set(capture) | set(replace), edit, analyzer):
        yield session


@contextmanager
def batched_patch(
    model: "Model",
    patches: "Mapping[int, Sequence[tuple[int, int, Any]]]",
    *,
    analyzer: str = "batched patch",
) -> Iterator[None]:
    """Overwrite single site states in a BATCHED forward, row by row.

    ``patches[step] = [(row, position, vector), ...]`` writes ``vector``
    (``(width,)``: the hidden state, or on a block-state stack the site state)
    over ``state[row, position]`` entering the layer execution ``step`` — one
    forward can then carry a different patch (step, source) per row.
    """
    module = torch_module(model, analyzer)
    stack = decoder_stack(module)
    _check_steps(stack, patches, analyzer)
    steps = [idx for idx in sorted(patches) if patches[idx]]
    carry = _carry_for(stack, analyzer, needed=bool(steps))

    def edit(idx: int, state: Any, layout: SiteLayout) -> Any:
        state = state.clone()
        for row, position, vector in patches[idx]:
            write_into(state, (row, position), vector, layout, analyzer, idx)
        return state

    with _site_hooks(stack, carry, steps, edit, analyzer):
        yield


@contextmanager
def step_inputs(model: "Model", steps: Iterable[int], on_input: Any, *,
                analyzer: str = "step inputs") -> Iterator[None]:
    """Call ``on_input(step, hidden)`` with the hidden state entering each of *steps*,
    whatever its batch size (:func:`residual_hooks` reads one sequence)."""
    stack = decoder_stack(torch_module(model, analyzer))
    steps = list(steps)
    _check_steps(stack, steps, analyzer)

    def act(idx: int, args: Any, kwargs: Any) -> None:
        on_input(idx, _hidden_of(args, kwargs, analyzer, idx))

    with _step_hooks(stack, steps, act):
        yield
