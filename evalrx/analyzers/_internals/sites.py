"""Execution steps of a decoder stack: where a white-box read or edit acts.

Everything in ``_internals`` addresses *execution steps*
(:mod:`evalrx.core.execution`): step ``s`` is the ``s``-th layer execution of
one forward. On a plain stack that is layer ``s``, so nothing changes there. On
a looped stack (Dory, Inkling 2 loop) a layer of the looped block has one step
per pass, and a hook on its module fires once per pass: :class:`StepClock`
tells the hook which step the current call is.

A looped module that the backend did not mark (``mark_looped``) would be read
as a plain stack. The clock catches it at the first forward, when a layer runs
more often than the plan says.
"""

from __future__ import annotations

from typing import Any

from evalrx.core.execution import (  # noqa: F401 - the address space, re-exported for _internals
    LOOP_ATTR,
    ExecutionPlan,
    Step,
    execution_plan,
    mark_looped,
)


class StepClock:
    """Tells a hook on a layer module which execution step the current call is.

    Calls are counted per module and the counts start again at every forward of
    *owner*, the module that runs the layers (each generated token is one such
    forward). ``with clock:`` installs the reset; :meth:`tick` is called once
    per layer call, by whoever hooks the layer.

    On a plain plan the step of a call is its layer whatever the count. The
    count is still kept there once *owner* has been seen to run the forwards: a
    layer that runs twice in one of them is a looped model without a
    ``LoopSpec``, and reading it as a plain stack would act on every pass.
    """

    def __init__(self, plan: ExecutionPlan, owner: Any) -> None:
        self.plan, self.owner = plan, owner
        self._counts: dict[int, int] = {}
        self._handle: Any = None
        self._owner_seen = False

    def __enter__(self) -> "StepClock":
        self._counts.clear()
        self._owner_seen = False
        self._handle = self.owner.register_forward_pre_hook(self._reset, with_kwargs=True)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def _reset(self, module: Any, args: Any, kwargs: Any) -> None:
        self._counts.clear()
        self._owner_seen = True

    def tick(self, layer: int) -> int:
        """Count one call of layer module *layer* and return its step."""
        if not self.plan.looped and not self._owner_seen:
            return layer
        call = self._counts.get(layer, 0)
        self._counts[layer] = call + 1
        return self.plan.step_of(layer, call)
