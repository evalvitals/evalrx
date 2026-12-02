"""Backend — a runtime that turns a ModelSpec into a Model.

The orthogonal decomposition: **capabilities come from the backend**,
**identity comes from the spec**.  The same :class:`~evalrx.core.spec.ModelSpec`
drives an API call (``api``), a high-throughput logprob batch (``vllm_offline``),
or a full internals capture (``hf_local``) — only the capability set differs.

This module is torch-free; concrete backends import their heavy deps lazily.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

from evalrx.core.capability import Capability

if TYPE_CHECKING:
    from evalrx.core.model import Model
    from evalrx.core.spec import ModelSpec


def call_sampling(deployed: dict[str, Any], call: dict[str, Any]) -> dict[str, Any]:
    """The decoding of one generate call: its own kwargs over the deployed ones.

    ``do_sample`` and ``temperature`` say one thing between them. A call that
    names a temperature and no ``do_sample`` is read by its temperature alone:
    a re-sampling probe at ``temperature=1.0`` samples on a model deployed
    greedy (``do_sample=False``), where merging key by key left the deployed
    ``do_sample=False`` in force and every sample came back the greedy answer.
    """
    merged = {**deployed, **call}
    if "temperature" in call and "do_sample" not in call:
        merged.pop("do_sample", None)
    return merged


@dataclass
class RuntimeConfig:
    """How to run a model — orthogonal to *which* model (that's the spec)."""

    device: str = "auto"
    dtype: str = "bfloat16"
    attn_impl: Optional[str] = None          # hf_local forces "eager" when attention is wanted
    max_new_tokens: int = 512
    #: The decoding the model is deployed with (``do_sample``, ``temperature``,
    #: ``top_p``, ``top_k``). ``hf_local`` and ``jax_local`` apply it to every
    #: generate call that does not pass its own, so a probe run with no
    #: arguments answers the way the labelled run did. The api backends carry
    #: their sampling in ``generate_fn``.
    sampling: dict[str, Any] = field(default_factory=dict)
    #: hf_local: prompts per padded batch in ``generate_batch`` (halved on a
    #: CUDA out-of-memory error). A batch runs until its longest answer ends,
    #: so throughput grows almost linearly with it: Qwen3.5-2B at a 2048-token
    #: cap took 4.3 s per prompt at 16, 2.8 s at 32 and 1.6 s at 64 (8.4 GB).
    batch_size: int = 32
    #: api: requests in flight at once in ``generate_batch``.
    concurrency: int = 8
    #: hf_local, TEXT-ONLY specs: render ``inputs.prompt`` as one user turn through
    #: the tokenizer's chat template (with ``spec.chat_template_kwargs``, e.g.
    #: ``enable_thinking=False``) before generate()/logprobs(). Off by default: a
    #: raw prompt is tokenised verbatim (completion mode), which is what every
    #: caller got before 2026-08-21 and what a pre-formatted prompt needs. The
    #: multimodal encode path always renders the template.
    apply_chat_template: bool = False
    #: hf_local: settings of the architecture itself that a checkpoint leaves open and
    #: reads from its config at forward time. They change what the weights compute, so a
    #: run records them with the model's identity. One key so far: ``"loop_passes"``, the
    #: passes a looped model makes over its shared block (``ModelSpec.loop``); unset =
    #: the checkpoint's own.
    arch: dict[str, Any] = field(default_factory=dict)
    engine_kwargs: dict[str, Any] = field(default_factory=dict)   # vllm_offline LLM(**)
    client_kwargs: dict[str, Any] = field(default_factory=dict)   # api client opts (e.g. logprobs=True)
    generate_fn: Optional[Callable[..., str]] = None              # api: simple text generate
    chat_fn: Optional[Callable[..., Any]] = None                  # api: tool-aware chat (returns ChatTurn)
    logprobs_fn: Optional[Callable[..., Any]] = None              # api: returns list[TokenLogprob]


class Backend(ABC):
    """Base for runtimes.  Declares the capability set it can provide."""

    kind: str = "base"
    capabilities: frozenset[Capability] = frozenset()

    @abstractmethod
    def build(self, spec: "ModelSpec", runtime: RuntimeConfig) -> "Model":
        """Construct a :class:`~evalrx.core.model.Model` for *spec* (lazy load)."""

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(kind={self.kind!r})"
