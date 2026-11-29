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
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterator

from evalrx.analyzers._internals.access import DecoderStack, decoder_stack, torch_module
from evalrx.analyzers._internals.sites import StepClock

if TYPE_CHECKING:
    from evalrx.core.model import Model

#: Where a layer keeps its router when the spec does not say (``ModulePaths.router``).
DEFAULT_ROUTER_PATH = "mlp.gate"


@dataclass
class Routing:
    """What one layer execution's router decided for the tokens of one forward."""

    logits: Any    # (tokens, n_experts) float32: the router's score of every expert
    chosen: Any    # (tokens, top_k) long: the experts each token was sent to
    weights: Any   # (tokens, top_k) float32: share of each chosen expert in the token's output; rows sum to 1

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


def _resolve(layer: Any, path: str) -> Any:
    module = layer
    for part in path.split("."):
        module = getattr(module, part, None)
        if module is None:
            return None
    return module


def _top_k(router: Any, layer: Any, path: str, config: Any) -> "int | None":
    """How many experts a token is sent to, where a router returns only its scores."""
    parent = _resolve(layer, path.rsplit(".", 1)[0]) if "." in path else layer
    for holder in (router, parent, config, getattr(config, "text_config", None)):
        for name in ("top_k", "num_experts_per_tok"):
            value = getattr(holder, name, None)
            if isinstance(value, int) and value > 0:
                return value
    return None


def _read(output: Any, top_k: "int | None") -> Routing:
    import torch

    if isinstance(output, (tuple, list)) and len(output) >= 3 and not torch.is_floating_point(output[2]):
        logits, weights, chosen = output[0], output[1], output[2]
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
    return Routing(logits=logits, chosen=chosen, weights=weights)


@contextmanager
def routing_capture(model: "Model", analyzer: str = "this analyzer") -> Iterator[RoutingSession]:
    """Record the routing of every layer execution of the forwards run inside the block.

    One sequence per forward (``model.forward``): the rows of a :class:`Routing` are its
    tokens. ``ValueError`` when no decoder layer has a router at the spec's path.
    """
    module = torch_module(model, analyzer)
    stack = decoder_stack(module)
    spec = getattr(model, "spec", None)
    path = getattr(getattr(spec, "module_paths", None), "router", None) or DEFAULT_ROUTER_PATH
    routers = [_resolve(layer, path) for layer in stack.layers]
    if not any(r is not None for r in routers):
        raise ValueError(f"{analyzer}: no decoder layer of {getattr(spec, 'key', '?')} has a router at "
                         f"{path!r} (ModulePaths.router); it reads the routing of a mixture-of-experts model")
    session = RoutingSession(stack=stack, routers=routers)
    clock = StepClock(stack.plan, stack.parent)
    config = getattr(module, "config", None)

    def hook_for(layer: int, router: Any) -> Any:
        top_k = _top_k(router, stack.layers[layer], path, config)

        def hook(_module: Any, _args: Any, output: Any) -> None:
            session.steps[clock.tick(layer)] = _read(output, top_k)

        return hook

    handles = [router.register_forward_hook(hook_for(layer, router))
               for layer, router in enumerate(routers) if router is not None]
    try:
        with clock:
            yield session
    finally:
        for handle in handles:
            handle.remove()
