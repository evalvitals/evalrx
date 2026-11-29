"""The layer executions of one forward pass: the address space of white-box reads and edits.

A plain decoder runs each layer module once per forward, so "layer 7" names one
point of the computation. A looped decoder (Dory, Inkling 2 loop) runs a block
of its layers several times per forward: one module then stands for several
points, the forward returns one hidden state and one attention map per layer
EXECUTION, and a hook on a looped layer fires once per pass.

An :class:`ExecutionPlan` lists those executions in the order the model runs
them: the layers before the looped block, the block once per pass, the layers
after it. Step ``s`` is the ``s``-th of them. On a plain stack step ``s`` is
layer ``s``.

The plan is read from the live config at every use (:func:`execution_plan`),
because the pass count is a run setting (``Model.at_loop_passes``). Which
config attributes hold it comes from the spec's
:class:`~evalrx.core.spec.LoopSpec`, which the backend leaves on the loaded
module (:func:`mark_looped`). This module is torch-free.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: Attribute of the loaded module that holds its spec's ``LoopSpec``.
LOOP_ATTR = "_evalrx_loop"


@dataclass(frozen=True)
class Step:
    """One layer execution of a forward."""

    index: int                 # position in execution order
    layer: int                 # index of the layer module in the stack
    call: int                  # which call of that module in one forward, from 0
    loop_pass: "int | None"    # pass of the looped block, from 1; None outside the block
    section: str               # "stack" on a plain decoder, else "input" | "loop" | "output"

    @property
    def label(self) -> str:
        """``L7`` for layer 7, ``L7@2`` for its execution in pass 2."""
        return f"L{self.layer}" if self.loop_pass is None else f"L{self.layer}@{self.loop_pass}"


@dataclass(frozen=True)
class ExecutionPlan:
    """The layer executions of one forward, in order.

    ``loop_start`` / ``loop_end`` bound the looped block (module indices,
    end-exclusive) and ``passes`` is how often it runs; a plain stack has an
    empty block.
    """

    n_layers: int
    loop_start: int = 0
    loop_end: int = 0
    passes: int = 1
    steps: "tuple[Step, ...]" = field(default=(), init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not 0 <= self.loop_start <= self.loop_end <= self.n_layers:
            raise ValueError(f"looped block [{self.loop_start}, {self.loop_end}) does not fit "
                             f"{self.n_layers} layers")
        if self.passes < 1:
            raise ValueError(f"a looped block runs at least once, got {self.passes} passes")
        steps: list[Step] = []

        def add(layer: int, call: int, loop_pass: "int | None", section: str) -> None:
            steps.append(Step(len(steps), layer, call, loop_pass, section))

        looped = self.looped
        for layer in range(self.loop_start):
            add(layer, 0, None, "input" if looped else "stack")
        for loop_pass in range(1, self.passes + 1):
            for layer in range(self.loop_start, self.loop_end):
                add(layer, loop_pass - 1, loop_pass, "loop")
        for layer in range(self.loop_end, self.n_layers):
            add(layer, 0, None, "output" if looped else "stack")
        object.__setattr__(self, "steps", tuple(steps))
        object.__setattr__(self, "_by_call", {(s.layer, s.call): s.index for s in steps})

    @property
    def looped(self) -> bool:
        """The stack has a looped block (whatever the pass count, 1 included)."""
        return self.loop_end > self.loop_start

    @property
    def n_steps(self) -> int:
        return len(self.steps)

    def step_of(self, layer: int, call: int) -> int:
        """The step of the ``call``-th execution (from 0) of layer module ``layer``."""
        try:
            return self._by_call[(layer, call)]  # type: ignore[attr-defined]
        except KeyError:
            times = sum(1 for s in self.steps if s.layer == layer)
            raise RuntimeError(
                f"decoder layer {layer} ran {call + 1} times in one forward, but the execution plan "
                f"has it {times} time(s). A model that loops over its layers needs a LoopSpec on its "
                "spec, so that hooks know which execution they are in."
            ) from None

    def steps_of_layer(self, layer: int) -> "list[int]":
        return [s.index for s in self.steps if s.layer == layer]

    def layer_of(self, step: int) -> int:
        return self.steps[step].layer

    def labels(self) -> "list[str]":
        return [s.label for s in self.steps]

    def describe(self) -> "dict[str, Any]":
        """The plan as plain data, for a trace's extras and an analyzer's findings."""
        out: dict[str, Any] = {"n_layers": self.n_layers, "n_steps": self.n_steps, "looped": self.looped}
        if self.looped:
            out.update(loop_start=self.loop_start, loop_end=self.loop_end, passes=self.passes,
                       steps=[[s.layer, s.loop_pass] for s in self.steps])
        return out


def mark_looped(module: Any, loop: Any) -> None:
    """Leave the spec's ``LoopSpec`` on the loaded *module* (``None`` clears it)."""
    if loop is None:
        module.__dict__.pop(LOOP_ATTR, None)
    else:
        module.__dict__[LOOP_ATTR] = loop


def _config_value(module: Any, dotted: str) -> int:
    value: Any = getattr(module, "config", None)
    for part in dotted.split("."):
        if not hasattr(value, part):
            raise AttributeError(f"the model's config has no {dotted!r} (broke at {part!r}); "
                                 "it comes from the spec's LoopSpec")
        value = getattr(value, part)
    return int(value)


def execution_plan(module: Any, n_layers: int) -> ExecutionPlan:
    """The plan of *module*'s decoder as its config stands now."""
    loop = getattr(module, "__dict__", {}).get(LOOP_ATTR)
    if loop is None:
        return ExecutionPlan(n_layers)
    start = _config_value(module, loop.start_attr)
    if loop.end_attr:
        end = _config_value(module, loop.end_attr)
    else:
        end = start + _config_value(module, loop.length_attr)
    return ExecutionPlan(n_layers, start, end, _config_value(module, loop.passes_attr))
