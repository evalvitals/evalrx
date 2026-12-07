"""Expert routing of a mixture-of-experts decoder, read by execution step.

In a mixture-of-experts layer a router scores every expert for every token and
the layer runs only the few with the best scores. :func:`routing_capture` hooks
each layer's router and keeps, per execution step (:mod:`.sites`), what the
router decided for one forward: its scores, the experts it chose and the
weight each chosen expert's output gets.

The choice is the model's own wherever the router returns it (transformers 5:
``(logits, weights, indices)``; the Inkling 2 loop router adds a per-expert
correction to the scores before it picks, so the best raw scores are not always
the chosen ones). A router that is a bare linear layer (Qwen3-MoE on
transformers 4) returns the scores only; the layer then takes the ``top_k``
largest after a softmax, and so does this module.

A layer without a router (a dense MLP between sparse ones) has no entry. The
read changes nothing in the forward.

:func:`routing_override` is the write side: it rewrites what a router hands its
layer (the experts and the factor each one's output is multiplied by) for chosen
execution steps and token rows, and leaves the rest of the forward to be
recomputed. It needs a layer that takes its router's choice as returned, which
the transformers 5 blocks do (``_, weights, chosen = gate(x)`` and then
``experts(x, chosen, weights)``); a layer that picks the experts itself from a
bare linear router's scores cannot be redirected this way
(:func:`routing_write_gap`). Every written step is checked: the layer's experts
module must have been called with the very tensors that were written.

An edit that names experts the router did not choose (:func:`send_to_next`)
needs the order the router picks in, which is not always the order of the
scores it returns (:func:`pick_order`). The order is rebuilt from the router's
own parts and checked against its choice at every edited row; a router that
picks by a rule this module does not rebuild is refused there.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, Sequence

from evalrx.analyzers._internals.access import DecoderStack, decoder_stack, torch_module
from evalrx.analyzers._internals.sites import StepClock

if TYPE_CHECKING:
    from evalrx.core.model import Model

#: Where a layer keeps its router when the spec does not say (``ModulePaths.router``).
DEFAULT_ROUTER_PATH = "mlp.gate"
#: Where a layer keeps the experts its router chooses among (``ModulePaths.experts``).
DEFAULT_EXPERTS_PATH = "mlp.experts"


@dataclass
class Routing:
    """What one layer execution's router decided for the tokens of one forward."""

    logits: Any    # (tokens, n_experts) float32: the router's score of every expert
    chosen: Any    # (tokens, top_k) long: the experts each token was sent to
    weights: Any   # (tokens, top_k) float32: share of each chosen expert in the token's output; rows sum to 1
    #: ``(weights, chosen)`` exactly as the router returned them (device, dtype, scale), kept
    #: when the capture ran with ``raw=True``: what :func:`force_rows` writes into another run.
    #: ``None`` for a router that returns its scores only.
    raw: Any = None

    @property
    def n_experts(self) -> int:
        return int(self.logits.shape[-1])

    @property
    def top_k(self) -> int:
        return int(self.chosen.shape[-1])

    def membership(self) -> Any:
        """``(tokens, n_experts)`` bool: expert ``e`` was chosen for token ``t``."""
        import torch

        out = torch.zeros(self.logits.shape, dtype=torch.bool)
        return out.scatter_(1, self.chosen, True)

    def load(self, positions: "list[int] | None" = None) -> Any:
        """``(n_experts,)`` counts: how many of the tokens (at *positions*; all when
        ``None``) each expert was chosen for."""
        import torch

        chosen = self.chosen if positions is None else self.chosen[positions]
        return torch.bincount(chosen.reshape(-1), minlength=self.n_experts).double()


@dataclass
class RoutingSession:
    """``steps[s]``: the :class:`Routing` of execution step ``s`` in the last forward."""

    stack: DecoderStack
    routers: list            # per layer module: its router, or None
    steps: "dict[int, Routing]" = field(default_factory=dict)

    @property
    def router_steps(self) -> "list[int]":
        """The steps whose layer has a router, in execution order."""
        return [s.index for s in self.stack.plan.steps if self.routers[s.layer] is not None]

    def take(self) -> "dict[int, Routing]":
        """The routing of the forward just run; the session is emptied for the next one."""
        missing = sorted(set(self.router_steps) - set(self.steps))
        if missing:
            raise RuntimeError(f"the routers of steps {missing[:8]} did not run in this forward")
        out, self.steps = self.steps, {}
        return out


def module_at(layer: Any, path: str) -> Any:
    """The submodule of *layer* at the dotted *path* (a router, its experts), or ``None``."""
    module = layer
    for part in path.split("."):
        module = getattr(module, part, None)
        if module is None:
            return None
    return module


def _top_k(router: Any, layer: Any, path: str, config: Any) -> "int | None":
    """How many experts a token is sent to, where a router returns only its scores."""
    parent = module_at(layer, path.rsplit(".", 1)[0]) if "." in path else layer
    for holder in (router, parent, config, getattr(config, "text_config", None)):
        for name in ("top_k", "num_experts_per_tok"):
            value = getattr(holder, name, None)
            if isinstance(value, int) and value > 0:
                return value
    return None


def _returns_choice(output: Any) -> bool:
    """The router returned ``(scores, weights, chosen experts)``, not its scores alone."""
    import torch

    return (isinstance(output, (tuple, list)) and len(output) >= 3 and torch.is_tensor(output[2])
            and not torch.is_floating_point(output[2]))


def _read(output: Any, top_k: "int | None", raw: bool = False) -> Routing:
    import torch

    kept = None
    if _returns_choice(output):
        logits, weights, chosen = output[0], output[1], output[2]
        if raw:
            kept = (weights.detach().reshape(-1, weights.shape[-1]).clone(),
                    chosen.detach().reshape(-1, chosen.shape[-1]).clone())
        logits = logits.detach().float().reshape(-1, logits.shape[-1]).cpu()
        chosen = chosen.detach().long().reshape(logits.shape[0], -1).cpu()
        weights = weights.detach().float().reshape(logits.shape[0], -1).cpu()
    else:
        logits = output[0] if isinstance(output, (tuple, list)) else output
        if top_k is None:
            raise ValueError("the router returns its scores only and neither it, its layer nor the config "
                             "says how many experts a token is sent to (top_k / num_experts_per_tok)")
        logits = logits.detach().float().reshape(-1, logits.shape[-1]).cpu()
        weights, chosen = torch.topk(torch.softmax(logits, dim=-1), top_k, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    return Routing(logits=logits, chosen=chosen, weights=weights, raw=kept)


def _routers(model: "Model", analyzer: str) -> "tuple[Any, DecoderStack, str, list]":
    """``(module, stack, router path, per layer its router or None)``; ``ValueError`` when no
    decoder layer has a router at the spec's path."""
    module = torch_module(model, analyzer)
    stack = decoder_stack(module)
    spec = getattr(model, "spec", None)
    path = getattr(getattr(spec, "module_paths", None), "router", None) or DEFAULT_ROUTER_PATH
    routers = [module_at(layer, path) for layer in stack.layers]
    if not any(r is not None for r in routers):
        raise ValueError(f"{analyzer}: no decoder layer of {getattr(spec, 'key', '?')} has a router at "
                         f"{path!r} (ModulePaths.router); it reads the routing of a mixture-of-experts model")
    return module, stack, path, routers


@contextmanager
def routing_capture(model: "Model", analyzer: str = "this analyzer", raw: bool = False) -> Iterator[RoutingSession]:
    """Record the routing of every layer execution of the forwards run inside the block.

    One sequence per forward (``model.forward``): the rows of a :class:`Routing` are its
    tokens. ``ValueError`` when no decoder layer has a router at the spec's path. With *raw*
    each :class:`Routing` also keeps the router's own tensors (:attr:`Routing.raw`).

    Inside a :func:`routing_override` block the capture reads what the routers returned
    before the override rewrote it when its block is the outer one, and what the layers
    used when it is the inner one (hooks run in the order they were installed).
    """
    module, stack, path, routers = _routers(model, analyzer)
    session = RoutingSession(stack=stack, routers=routers)
    clock = StepClock(stack.plan, stack.parent)
    config = getattr(module, "config", None)

    def hook_for(layer: int, router: Any) -> Any:
        top_k = _top_k(router, stack.layers[layer], path, config)

        def hook(_module: Any, _args: Any, output: Any) -> None:
            session.steps[clock.tick(layer)] = _read(output, top_k, raw)

        return hook

    handles = [router.register_forward_hook(hook_for(layer, router))
               for layer, router in enumerate(routers) if router is not None]
    try:
        with clock:
            yield session
    finally:
        for handle in handles:
            handle.remove()


# -- the write side ----------------------------------------------------------------------------


def pick_order(router: Any, logits: Any) -> Any:
    """What *router* takes its ``top_k`` largest of, for the scores *logits* it returned:
    ``(rows, n_experts)`` float32.

    A router with a per-expert correction (``e_score_correction_bias``: Inkling 2 loop,
    DeepSeek-V3) picks by its scoring function of the scores plus the correction, so its
    best raw scores are not always the chosen ones. Any other router here picks by a softmax
    of the scores, which keeps their order. Whether the result is the order the router
    really used is for the caller to check against its choice (:func:`send_to_next` does):
    a router can restrict the pick further (DeepSeek-V3 picks within the best groups).
    """
    import torch

    scores = logits.detach().float().reshape(-1, logits.shape[-1])
    bias = getattr(router, "e_score_correction_bias", None)
    if bias is None:
        return scores
    score_fn = getattr(router, "score_fn", None) or torch.sigmoid
    return score_fn(scores) + bias.detach().to(scores.device, scores.dtype)


@dataclass
class RouterCall:
    """What a router returned for one layer execution, as its layer is about to use it."""

    step: int
    logits: Any    # (rows, n_experts): the router's score of every expert, as returned
    weights: Any   # (rows, top_k): the factor each chosen expert's output is multiplied by, as returned
    chosen: Any    # (rows, top_k) long: the experts each row was sent to
    router: Any = None   # the router module (``None``: it picked by the scores it returned)

    def order(self) -> Any:
        """``(rows, n_experts)`` float32: what the router took its ``top_k`` largest of
        (:func:`pick_order`)."""
        return pick_order(self.router, self.logits)


#: An edit of one router call: the ``(weights, chosen)`` the layer is to use instead (new
#: tensors of the same shapes), or ``None`` to leave the call as it is.
RoutingEdit = Callable[[RouterCall], "tuple[Any, Any] | None"]


def _rows(call: RouterCall, positions: "Sequence[int]") -> Any:
    import torch

    rows = torch.as_tensor(list(positions), dtype=torch.long, device=call.chosen.device)
    if rows.numel() and int(rows.max()) >= call.chosen.shape[0]:
        raise ValueError(f"a routing edit names token row {int(rows.max())} and the router of step {call.step} "
                         f"saw {call.chosen.shape[0]} rows; it edits one sequence per forward")
    return rows


def keep_rows() -> RoutingEdit:
    """Write the router's own choice back unchanged, through the write path: the forward must
    come out as it does without the override (the check of an analyzer that writes)."""

    def edit(call: RouterCall) -> "tuple[Any, Any]":
        return call.weights.clone(), call.chosen.clone()

    return edit


def switch_off(positions: "Sequence[int]") -> RoutingEdit:
    """The chosen experts of the tokens at *positions* contribute nothing: their factors are
    set to 0. Other tokens, and whatever else the layer adds for these tokens (a shared
    expert every token passes), are untouched."""

    def edit(call: RouterCall) -> "tuple[Any, Any]":
        weights = call.weights.clone()
        weights[_rows(call, positions)] = 0
        return weights, call.chosen.clone()

    return edit


def send_to_next(positions: "Sequence[int]") -> RoutingEdit:
    """The tokens at *positions* are sent to the experts the router ranked just below the
    ones it chose (the next ``top_k`` in the order it picks in, best first:
    :meth:`RouterCall.order`), with the factors of the original choice in the same order of
    strength. The size of the write stays what it was; only which experts do the work changes.

    ``ValueError`` when the router's own choice at one of these rows is not the ``top_k``
    of that order (ties apart): the router picks by a rule this module does not rebuild, and
    "the experts just below" would name the wrong ones."""

    def edit(call: RouterCall) -> "tuple[Any, Any]":
        import torch

        k, n = int(call.chosen.shape[-1]), int(call.logits.shape[-1])
        if n < 2 * k:
            raise ValueError(f"the router chooses {k} of {n} experts: there are not {k} others to send a token to")
        rows = _rows(call, positions)
        own = call.chosen[rows]
        order = call.order()[rows]
        rest = order.scatter(1, own, float("-inf"))
        if rows.numel():
            off = order.gather(1, own).min(dim=-1).values < rest.max(dim=-1).values
            if bool(off.any()):
                raise ValueError(
                    f"the router of step {call.step} ({type(call.router).__name__}) did not choose the {k} best "
                    f"experts of the order rebuilt for it at {int(off.sum())} of {int(rows.numel())} rows; it "
                    "picks by another rule, so the experts ranked just below its choice cannot be named")
        weights, chosen = call.weights.clone(), call.chosen.clone()
        chosen[rows] = torch.topk(rest, k, dim=-1).indices
        weights[rows] = call.weights[rows].sort(dim=-1, descending=True).values
        return weights, chosen

    return edit


def force_rows(positions: "Sequence[int]", raw: Any) -> RoutingEdit:
    """The tokens at *positions* get the routing another run had at the same rows: *raw* is
    that run's :attr:`Routing.raw` at the step (``(weights, chosen)`` of every row)."""
    if raw is None:
        raise ValueError("no raw routing to write (capture the donor with routing_capture(..., raw=True))")

    def edit(call: RouterCall) -> "tuple[Any, Any]":
        donor_weights, donor_chosen = raw
        if donor_chosen.shape != call.chosen.shape:
            raise ValueError(f"the donor's routing at step {call.step} is {tuple(donor_chosen.shape)} and the "
                             f"run's is {tuple(call.chosen.shape)}; the two runs must hold the same tokens")
        rows = _rows(call, positions)
        weights, chosen = call.weights.clone(), call.chosen.clone()
        weights[rows] = donor_weights.to(weights.device, weights.dtype)[rows]
        chosen[rows] = donor_chosen.to(chosen.device)[rows]
        return weights, chosen

    return edit


@dataclass
class OverrideSession:
    """Which edited steps ran in the last forward, and which of the written choices the
    layers' experts were called with."""

    stack: DecoderStack
    routers: list
    wanted: "frozenset[int]"
    applied: "set[int]" = field(default_factory=set)
    written: "set[int]" = field(default_factory=set)
    consumed: "set[int]" = field(default_factory=set)

    def verify(self) -> None:
        """Every edited step ran in the forward just made, and every choice that was written is
        the one its layer's experts were called with; ``RuntimeError`` otherwise. Empties the
        session for the next forward."""
        missing = sorted(self.wanted - self.applied)
        unused = sorted(self.written - self.consumed)
        self.applied, self.written, self.consumed = set(), set(), set()
        if missing:
            raise RuntimeError(f"the routers of steps {missing[:8]} did not run in this forward")
        if unused:
            raise RuntimeError(f"the layers of steps {unused[:8]} did not hand the written routing to their "
                               "experts; the override had no effect there")


def routing_write_gap(model: "Model", analyzer: str = "this analyzer") -> "str | None":
    """Why the routing of *model* cannot be rewritten by a hook on its routers, or ``None``.
    Read off the modules, without a forward."""
    import torch.nn as nn

    try:
        _module, stack, path, routers = _routers(model, analyzer)
    except ValueError as exc:
        return str(exc)
    spec = getattr(model, "spec", None)
    experts_path = getattr(getattr(spec, "module_paths", None), "experts", None) or DEFAULT_EXPERTS_PATH
    bare = [i for i, router in enumerate(routers) if isinstance(router, nn.Linear)]
    if bare:
        return (f"{analyzer}: the router of layers {bare[:8]} is a bare linear layer that returns its scores "
                "only, and the layer picks the experts itself, so a hook on the router cannot change the "
                "choice (the mixture-of-experts blocks of transformers 5 take the choice their router returns)")
    lone = [i for i, router in enumerate(routers)
            if router is not None and module_at(stack.layers[i], experts_path) is None]
    if lone:
        return (f"{analyzer}: layers {lone[:8]} have a router and no experts module at {experts_path!r} "
                "(ModulePaths.experts), so a written choice could not be checked against what the layer runs")
    return None


@contextmanager
def routing_override(model: "Model", edits: "Mapping[int, RoutingEdit]",
                     analyzer: str = "this analyzer") -> Iterator[OverrideSession]:
    """Rewrite the routing of the execution steps in *edits* for the forwards run inside the block.

    ``edits[step]`` gets the :class:`RouterCall` of that step and returns the ``(weights,
    chosen)`` its layer is to use (:func:`switch_off`, :func:`send_to_next`,
    :func:`force_rows`, :func:`keep_rows`). The layer then runs the experts named there;
    everything downstream is recomputed. One sequence per forward: a row is a token.

    Call :meth:`OverrideSession.verify` after each forward. ``ValueError`` when the model's
    routing cannot be rewritten (:func:`routing_write_gap`) or a step has no router.
    """
    gap = routing_write_gap(model, analyzer)
    if gap:
        raise ValueError(gap)
    _module, stack, _path, routers = _routers(model, analyzer)
    spec = getattr(model, "spec", None)
    experts_path = getattr(getattr(spec, "module_paths", None), "experts", None) or DEFAULT_EXPERTS_PATH
    edits = dict(edits)
    for step in edits:
        if not 0 <= step < stack.n_steps:
            raise ValueError(f"{analyzer}: step {step} outside [0, {stack.n_steps})")
        if routers[stack.plan.layer_of(step)] is None:
            raise ValueError(f"{analyzer}: the layer of step {step} has no router")
    session = OverrideSession(stack=stack, routers=routers, wanted=frozenset(edits))
    clock = StepClock(stack.plan, stack.parent)
    pending: "dict[int, tuple[int, Any, Any]]" = {}     # layer -> (step, weights, chosen) just written

    def router_hook(layer: int) -> Any:
        def hook(_module: Any, _args: Any, output: Any) -> Any:
            step = clock.tick(layer)
            pending.pop(layer, None)
            if step not in edits:
                return None
            if not _returns_choice(output):
                raise ValueError(f"{analyzer}: the router of step {step} returned its scores only; its "
                                 "routing cannot be rewritten by a hook on the router")
            call = RouterCall(step=step, logits=output[0], weights=output[1], chosen=output[2], router=_module)
            session.applied.add(step)
            new = edits[step](call)
            if new is None:
                return None
            weights, chosen = new
            if weights.shape != call.weights.shape or chosen.shape != call.chosen.shape:
                raise ValueError(f"{analyzer}: the edit of step {step} changed the shape of the routing "
                                 f"({tuple(call.chosen.shape)} -> {tuple(chosen.shape)})")
            session.written.add(step)
            pending[layer] = (step, weights, chosen)
            return (output[0], weights, chosen, *output[3:])

        return hook

    def experts_hook(layer: int) -> Any:
        def hook(_module: Any, args: Any, kwargs: Any) -> None:
            entry = pending.pop(layer, None)
            if entry is None:
                return
            step, weights, chosen = entry
            given = [*args, *kwargs.values()]
            if any(value is chosen for value in given) and any(value is weights for value in given):
                session.consumed.add(step)

        return hook

    layers = sorted({stack.plan.layer_of(step) for step in edits})
    handles = []
    for layer in layers:
        handles.append(routers[layer].register_forward_hook(router_hook(layer)))
        handles.append(module_at(stack.layers[layer], experts_path).register_forward_pre_hook(
            experts_hook(layer), with_kwargs=True))
    try:
        with clock:
            yield session
    finally:
        for handle in handles:
            handle.remove()
