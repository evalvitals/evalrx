"""HF-local backend — the only InternalsHandle path.

Loads any spec via ``transformers`` and captures internals.  Two-tier capture:

  * **HF flags** (``output_attentions`` / ``output_hidden_states`` / logits) cover
    attention, residual-stream hidden states and logits with NO module-path
    surgery — this is the high-value common path.
  * **hooks + runtime path discovery** (:mod:`evalrx.models.backends.hf.discover`) are
    only needed beyond what flags give. The write-side analyzers (attention
    knockout, causal tracing, gradient attribution) install them themselves
    around an ordinary ``forward`` call — see :mod:`evalrx.analyzers._internals`.

Attention capture REQUIRES eager attention (sdpa/flash silently return ``None``),
so when the model declares ``eager_required_for_attn`` we force
``attn_implementation="eager"``.  ``torch`` / ``transformers`` are imported
lazily so this module imports on a torch-free install.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from typing import Any, Callable, TypeVar

from evalrx.core.capability import Capability, CapabilityError
from evalrx.core.case import Inputs
from evalrx.core.model import Model, TokenLogprob, Trace
from evalrx.core.spec import AttnSemantics
from evalrx.core.tool import ChatTurn
from evalrx.models._media import AUDIO_SAMPLE_RATE, resolve_audio
from evalrx.models.backends.base import Backend, RuntimeConfig, call_sampling
from evalrx.models.backends.hf._util import (  # noqa: F401
    _check_audio_duration,
    _collect_message_images,
    _new_tokens,
    _populate_audio_extras,
    _populate_vision_extras,
    _read_nested_attr,
    collate_encodings,
    last_answer_message,
    media_encoders_without_grad,
)
from evalrx.models.backends.hf.decoding import ContrastiveDecodingMixin
from evalrx.models.backends.hf.specialists import SpecialistRepairsMixin

logger = logging.getLogger(__name__)

_R = TypeVar("_R")

#: Multimodal families whose batched answers were checked against one input at
#: a time on a real checkpoint (float32, greedy, images or clips of different
#: sizes: identical text on every input, logprobs within 1e-3). A stacked batch
#: that a family's ``generate`` reads wrongly would give plausible wrong
#: answers rather than an error, so any other multimodal family runs one input
#: at a time until it is checked and added here.
BATCHED_MULTIMODAL_FAMILIES = frozenset(
    {"qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_5", "qwen2_audio", "inkling2_loop"})

# capability -> HF forward flag
_CAPTURE_FLAGS = {
    Capability.ATTENTION: "output_attentions",
    Capability.HIDDEN_STATES: "output_hidden_states",
}


class HFLocalModel(ContrastiveDecodingMixin, SpecialistRepairsMixin, Model):
    """A locally-loaded HF model, constructed from a :class:`ModelSpec`."""

    def __init__(self, spec, runtime: RuntimeConfig) -> None:
        self.spec = spec
        self.runtime = runtime
        self._hf: tuple[Any, Any] | None = None  # (model, processor) — lazy
        self._ifcd_editors: dict[str, Any] = {}
        self._detect_engines: dict[str, Any] = {}
        self._audio_text_engines: dict[tuple[str, str], Any] = {}
        self._audio_api_specialist_engines: dict[str, Any] = {}
        self._vision_api_specialist_engines: dict[str, Any] = {}
        self._vision_specialist_engines: dict[str, Any] = {}
        caps = {
            Capability.GENERATE,
            Capability.LOGITS,
            Capability.LOGPROBS,
            Capability.HIDDEN_STATES,
            # forward(spec=CaptureSpec(with_grad=True)) keeps the autograd graph;
            # gradient analyzers differentiate a logit target w.r.t. hooked
            # activations (torch.autograd.grad — no parameter .grad is written).
            Capability.GRADIENTS,
        }
        if spec.attn_semantics is not AttnSemantics.NONE:
            caps.add(Capability.ATTENTION)
        # TOOL_CALLS is a CONDITIONAL capability for local models: the backend
        # provides the channel, but tool-calling only works if the model's chat
        # template renders tools (declared per-model via spec.tool_calling).
        if spec.tool_calling:
            caps.add(Capability.TOOL_CALLS)
        # A looped stack returns one hidden state and one attention map per layer
        # EXECUTION, and a hook on a looped layer fires once per pass. The capture
        # capabilities are granted all the same: analyzers/_internals addresses execution
        # steps, and a white-box analyzer that still indexes the decoder by layer module
        # is refused on a looped model by Analyzer.execution_steps, not by a capability.
        # LOOP_PASSES: more than one pass count to choose from.
        if spec.loop is not None and spec.loop.variable:
            caps.add(Capability.LOOP_PASSES)
        # ROUTING: a mixture of experts whose router the spec locates (a hook on it reads
        # the routing of every layer execution).
        if spec.is_moe and spec.module_paths.router:
            caps.add(Capability.ROUTING)
        self.capabilities = frozenset(caps)
        unknown = sorted(set(runtime.arch) - set(self._ARCH_KEYS))
        if unknown:
            raise ValueError(f"{spec.key}: unknown runtime.arch keys {unknown}; known: {list(self._ARCH_KEYS)}")
        if "loop_passes" in runtime.arch:
            self._check_passes(runtime.arch["loop_passes"])  # before any weight is read
        self.modalities = frozenset(spec.modalities)  # text / image / audio / video, from the spec

    @classmethod
    def from_loaded(
        cls, model, tokenizer, spec=None, runtime: "RuntimeConfig | None" = None
    ) -> "HFLocalModel":
        """Wrap an ALREADY-LOADED HF model + tokenizer (the ``wrap()`` on-ramp).

        Unlike the spec-driven path, no weights are fetched: we inject the live
        ``(model, processor)`` directly and skip :meth:`load`.  The spec is inferred
        from the model when not given, and the attention capability is verified
        against the live ``attn_implementation`` (eager is required, else the model
        returns ``None`` attentions) — flipping it to eager when possible.
        """
        from evalrx.models.backends.hf.inference import infer_spec

        spec = spec or infer_spec(model, tokenizer)
        self = cls(spec, runtime or RuntimeConfig())
        self._apply_family_shims(model, tokenizer)
        self._hf = (model, tokenizer)  # bypass lazy load(); a bare tokenizer acts as processor
        self._apply_arch()
        if Capability.ATTENTION in self.capabilities:
            self._ensure_eager_attention(model)
        return self

    #: Families whose repo code targets an older transformers generate() loop.
    _GENERATE_SHIM_FAMILIES = frozenset({"nemotron_h", "nemotron_h_omni"})

    def _apply_family_shims(self, model, processor) -> None:
        """Per-family fixes so a loaded handle generates the way its authors intended.

        NemotronH remote code (Nemotron 3 Nano, model card "tested on 4.48.3"):

        * its ``prepare_inputs_for_generation`` builds the hybrid Mamba/attention
          cache only when ``past_key_values is None``, but transformers >= 4.5x
          pre-builds a ``DynamicCache`` for any class not named like a Mamba model
          -> the repo code then warns "no NemotronHHybridDynamicCache provided"
          and recomputes the whole sequence every step (1.9 tok/s on the 4B,
          2026-08-21). Telling generate() the model has no default dynamic cache
          restores the repo's own cache path.
        * its chat template closes every turn with ``<|im_end|>`` (the
          tokenizer's eos_token, id 11) while ``generation_config.eos_token_id``
          is ``</s>`` (2): generate() never stops and pads to the cap with
          ``<|im_end|>\n`` pairs. Stopping on the tokenizer's EOS too fixes it.

        Applied to the top-level model AND an embedded ``language_model`` (the
        Omni wrapper generates through it). No-op for every other family.

        A spec with an ``answer_prefix`` also stops on its ``answer_stop`` tokens,
        and the two tokens of a spec's ``turn`` are looked up here.
        """
        if self.spec.family in self._GENERATE_SHIM_FAMILIES:
            import types

            tok = getattr(processor, "tokenizer", processor)
            tok_eos = getattr(tok, "eos_token_id", None)
            for target in (model, getattr(model, "language_model", None)):
                if target is None:
                    continue
                if hasattr(target, "_supports_default_dynamic_cache"):
                    target._supports_default_dynamic_cache = types.MethodType(lambda _self: False, target)
                if tok_eos is not None:
                    self._also_stop_on(target, [int(tok_eos)], "tokenizer eos")
        if self.spec.answer_prefix and self.spec.answer_stop:
            # The prefix opened the answer and these tokens close it. A model that writes
            # several messages per turn would otherwise go on to the next one.
            tok = getattr(processor, "tokenizer", processor)
            ids = [tok.convert_tokens_to_ids(t) for t in self.spec.answer_stop]
            unknown = [t for t, i in zip(self.spec.answer_stop, ids)
                       if i is None or i == getattr(tok, "unk_token_id", None)]
            if unknown:
                raise ValueError(f"{self.spec.key}: spec.answer_stop tokens {unknown} are not in the vocabulary")
            self._also_stop_on(model, [int(i) for i in ids], "the answer's closing token")
        # the white-box access reads the looped block's layout through this mark
        from evalrx.core.execution import mark_looped

        mark_looped(model, self.spec.loop)
        self._turn_ids = None
        if self.spec.turn is not None:
            tok = getattr(processor, "tokenizer", processor)
            names = (self.spec.turn.message_open, self.spec.turn.answer_open, self.spec.turn.message_end)
            ids = [tok.convert_tokens_to_ids(t) for t in names]
            unknown = [t for t, i in zip(names, ids) if i is None or i == getattr(tok, "unk_token_id", None)]
            if unknown:
                raise ValueError(f"{self.spec.key}: spec.turn tokens {unknown} are not in the vocabulary")
            self._turn_ids = (int(ids[0]), int(ids[1]), int(ids[2]))
        self._suppress_talker_audio(model)

    #: ``(message_open, answer_open, message_end)`` token ids of ``spec.turn``, set at load.
    _turn_ids: "tuple[int, int, int] | None" = None

    def _answer_text(self, tok: Any, new_ids: Any, prompt_ids: Any) -> str:
        """The text of one generated row. For a spec with a ``turn`` that is the content of
        the turn's last answer message (:func:`last_answer_message`), not the thinking
        messages and earlier answer messages before it; the prompt opened the first
        message itself when it ends on the answer-open token (``spec.answer_prefix``)."""
        if self._turn_ids is None:
            return tok.decode(new_ids, skip_special_tokens=True)
        opened = len(prompt_ids) > 0 and int(prompt_ids[-1]) == self._turn_ids[1]
        content = last_answer_message([int(t) for t in new_ids], *self._turn_ids, opened=opened)
        return tok.decode(content, skip_special_tokens=True)

    def _also_stop_on(self, target, token_ids: "list[int]", what: str) -> None:
        """Add *token_ids* to ``target.generation_config.eos_token_id``."""
        gen_cfg = getattr(target, "generation_config", None)
        if gen_cfg is None:
            return
        current = gen_cfg.eos_token_id
        ids = list(current) if isinstance(current, (list, tuple)) else ([current] if current is not None else [])
        new = [i for i in token_ids if i not in ids]
        if new:
            gen_cfg.eos_token_id = ids + new
            logger.info("%s: generation stops on %s %s as well (was %s)", self.spec.key, what, new, current)

    def _suppress_talker_audio(self, model) -> None:
        """Never synthesize speech through an omni model's talker for a text benchmark.

        Qwen3-Omni-Instruct (config ``enable_audio_output=True`` on the
        published checkpoint) sets ``self.has_talker = True`` at load, and its
        own ``generate()`` defaults ``return_audio`` to ``self.has_talker``
        when the caller doesn't pass it. Every call then runs the full
        text-to-speech pipeline and returns ``(thinker_result.sequences,
        talker_wav)`` -- a 2-tuple whose first element is ``[batch, seq_len]``
        (batch first, not the single flat token sequence every other
        ``model.generate()`` call site in this file assumes) -- instead of
        just the thinker's text. Decoding that shape produced a batch-decode
        (a Python list containing one string) that downstream code treated as
        already-final text, so every generation surfaced as its own repr:
        seen live on Qwen3-Omni-30B-A3B-Instruct/MMAU, every one of 128
        cases, 2026-08-27 -- ``"['user\\n...\\nassistant\\nA']"``, not ``"A"``.

        Nothing in this codebase's analysis reads a talker's audio output, so
        request ``return_audio=False`` once here (read live off ``has_talker``
        rather than a hard-coded family list, matching this module's
        convention) instead of at all nine ``model.generate()`` call sites.
        """
        if not callable(getattr(model, "generate", None)):
            return
        original_generate = model.generate
        if getattr(original_generate, "_evalrx_talker_suppressed", False):
            return  # already wrapped (re-entrant load/wrap paths)

        def _generate_without_talker(*args, **kwargs):
            if getattr(model, "has_talker", False):
                kwargs.setdefault("return_audio", False)
            return original_generate(*args, **kwargs)

        setattr(_generate_without_talker, "_evalrx_talker_suppressed", True)
        model.generate = _generate_without_talker

    @staticmethod
    def _ensure_eager_attention(model) -> None:
        """Best-effort switch to eager attention so ``output_attentions`` is populated.

        sdpa / flash_attention_2 silently return ``None`` attentions.  Newer
        transformers expose ``set_attn_implementation``; otherwise we set the config
        flag and warn that a reload may be required for it to take effect.
        """
        config = getattr(model, "config", None)
        current = getattr(config, "_attn_implementation", None) if config is not None else None
        if current == "eager":
            return
        if hasattr(model, "set_attn_implementation"):
            try:
                model.set_attn_implementation("eager")
                return
            except Exception:  # pragma: no cover - falls through to the config flag
                pass
        if config is not None:
            config._attn_implementation = "eager"
            import warnings

            msg = (
                f"wrapped model used attn_implementation={current!r}; set it to 'eager' for "
                "attention capture. If attentions come back empty, reload the model with "
                "from_pretrained(..., attn_implementation='eager')."
            )
            logger.warning(msg)
            warnings.warn(msg, stacklevel=2)

    def unembed_weight(self):
        """The lm_head / unembedding weight ``(vocab, dim)`` for logit-lens.

        A head that scales each token's logit by a learned factor (Dory's ``DoryLMHead``:
        ``logits = (W h) * logit_scale * logit_scale_factor``) is returned with that
        factor folded into its rows, in float32, so ``W @ h`` is the head's own output.
        With the bare weight the readout of the final state named another token than the
        model on over half the positions of a random-init Dory.
        """
        from evalrx.models.backends.hf.discover import get_unembed

        model, _ = self._loaded
        head = get_unembed(model)
        weight = getattr(head, "weight", None)
        scale = getattr(head, "logit_scale", None)
        if weight is None or scale is None:
            return weight
        factor = scale.float() * float(getattr(head, "logit_scale_factor", 1.0))
        return weight.float() * factor[:, None].to(weight.device)

    def final_norm(self):
        """The final normalization module before the unembed (``None`` if not found).

        RMSNorm-family models need ``lm_head(norm(h_i))``, not ``lm_head(h_i)``,
        for faithful intermediate-layer readout (DeCo reference implementation).
        """
        from evalrx.models.backends.hf.discover import get_final_norm

        model, _ = self._loaded
        return get_final_norm(model)

    # -- looped models ---------------------------------------------------
    #: ``RuntimeConfig.arch`` keys this backend applies.
    _ARCH_KEYS = ("loop_passes",)

    def _check_passes(self, passes: Any) -> int:
        loop = self.spec.loop
        if loop is None:
            raise ValueError(f"{self.spec.key} is not a looped model: it has no pass count to set")
        if isinstance(passes, bool) or not isinstance(passes, int) or passes not in loop.choices:
            raise ValueError(f"{self.spec.key}: loop passes must be one of {list(loop.choices)}; got {passes!r}")
        return passes

    def _loop_holder(self) -> tuple[Any, str]:
        """``(config object, attribute)`` of the live pass count.

        The model code reads it at every forward, so a new value takes effect on the
        next call (checked on Dory and Inkling 2 loop, transformers 5.24.1).
        """
        loop = self.spec.loop
        if loop is None:
            raise ValueError(f"{self.spec.key} is not a looped model: it has no pass count")
        model, _ = self._loaded
        head, _, name = loop.passes_attr.rpartition(".")
        holder = _read_nested_attr(model.config, head, default=None) if head else model.config
        if holder is None or not hasattr(holder, name):
            raise AttributeError(f"{self.spec.key}: the loaded config has no {loop.passes_attr!r} "
                                 "(spec.loop.passes_attr)")
        return holder, name

    def _apply_arch(self) -> None:
        """Write ``runtime.arch`` into the loaded model's config."""
        if "loop_passes" in self.runtime.arch:
            holder, name = self._loop_holder()
            before = getattr(holder, name)
            setattr(holder, name, self._check_passes(self.runtime.arch["loop_passes"]))
            logger.info("%s: loop passes (%s) = %s (the checkpoint's: %s)", self.spec.key, name,
                        getattr(holder, name), before)

    def loop_passes(self) -> "int | None":
        if self.spec.loop is None:
            return None
        holder, name = self._loop_holder()
        return int(getattr(holder, name))

    def loop_choices(self) -> tuple[int, ...]:
        return tuple(self.spec.loop.choices) if self.spec.loop is not None else ()

    @contextmanager
    def at_loop_passes(self, passes: int) -> Iterator[None]:
        if Capability.LOOP_PASSES not in self.capabilities:
            raise CapabilityError(analyzer="at_loop_passes", model=repr(self), missing={Capability.LOOP_PASSES})
        holder, name = self._loop_holder()
        before = getattr(holder, name)
        setattr(holder, name, self._check_passes(passes))
        try:
            yield
        finally:
            setattr(holder, name, before)

    # -- lazy load -----------------------------------------------------
    def load(self) -> None:
        import time

        import torch
        import transformers

        start = time.monotonic()
        logger.info(
            "loading %s from %s (backend=hf_local, dtype=%s, device=%s)",
            self.spec.key, self.spec.hf_repo, self.runtime.dtype, self.runtime.device,
        )
        auto_cls = getattr(transformers, self.spec.auto_class)
        proc_cls = getattr(transformers, self.spec.processor_class, transformers.AutoProcessor)

        attn_impl = self.runtime.attn_impl
        if (
            attn_impl is None
            and self.spec.eager_required_for_attn
            and Capability.ATTENTION in self.capabilities
        ):
            attn_impl = "eager"  # sdpa/flash return None attentions

        # Use `dtype` (the current transformers param; `torch_dtype` is deprecated).
        kwargs: dict[str, Any] = dict(
            dtype=getattr(torch, self.runtime.dtype),
            trust_remote_code=self.spec.trust_remote_code,
        )
        if attn_impl:
            kwargs["attn_implementation"] = attn_impl

        device = self.runtime.device
        if device in (None, "auto") or isinstance(device, dict):
            # device_map path (multi-GPU / sharded) — needs accelerate
            model = auto_cls.from_pretrained(
                self.spec.hf_repo, device_map=device or "auto", **kwargs
            )
        else:
            # explicit single device ("cuda" / "cuda:0" / "cpu") — no accelerate dependency
            model = auto_cls.from_pretrained(self.spec.hf_repo, **kwargs).to(device)
        model.eval()
        processor = proc_cls.from_pretrained(
            self.spec.hf_repo, trust_remote_code=self.spec.trust_remote_code
        )

        # Verify the declared TOOL_CALLS capability against the actual template.
        if self.spec.tool_calling:
            tok = getattr(processor, "tokenizer", processor)
            template = getattr(tok, "chat_template", None) or ""
            if "tools" not in template:
                import warnings

                msg = (
                    f"{self.spec.key!r}: spec.tool_calling=True but the chat template has no "
                    "'tools' handling — tool-calling may not render. Verify the checkpoint."
                )
                logger.warning(msg)
                warnings.warn(msg)
        self._apply_family_shims(model, processor)
        self._hf = (model, processor)
        self._apply_arch()
        logger.info(
            "loaded %s in %.1fs (capabilities=%s)",
            self.spec.key, time.monotonic() - start, sorted(c.value for c in self.capabilities),
        )

    @property
    def _loaded(self):
        if self._hf is None:
            self.load()
        return self._hf

    @staticmethod
    def _as_prompt(inputs: Any) -> str:
        return inputs.prompt if isinstance(inputs, Inputs) else str(inputs)

    def _render_text_prompt(self, tok: Any, prompt: str) -> str:
        """The text a TEXT-ONLY spec feeds the tokenizer.

        With ``runtime.apply_chat_template`` the prompt becomes one user turn
        rendered through the chat template, carrying ``spec.chat_template_kwargs``
        (``enable_thinking=False`` for the reasoning checkpoints) and followed by
        ``spec.answer_prefix`` (the opening of the answer, where the template has
        no switch that turns thinking off). Without it —
        the default — the prompt is tokenised verbatim: completion mode, where
        an instruct/thinking model writes its own ``<think>`` block and never
        sees the thinking switch (Qwen3.5-2B ran 8192 tokens that way on a
        causal-judgement item, 2026-08-21).
        """
        if not self.runtime.apply_chat_template:
            return prompt
        if not getattr(tok, "chat_template", None) or not hasattr(tok, "apply_chat_template"):
            logger.warning("%s: apply_chat_template requested but the tokenizer has no chat "
                           "template; tokenising the raw prompt", self.spec.key)
            return prompt
        return tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
            **self.spec.chat_template_kwargs,
        ) + self.spec.answer_prefix

    def _encode(self, prompt: str):
        import torch  # noqa: F401

        model, processor = self._loaded
        tok = getattr(processor, "tokenizer", processor)
        text = self._render_text_prompt(tok, prompt)
        if text is prompt:
            enc = tok(text, return_tensors="pt")
        else:
            # a rendered template already carries BOS; a second one shifts every
            # position the white-box analyzers read
            enc = tok(text, return_tensors="pt", add_special_tokens=False)
        device = next(model.parameters()).device
        return {k: v.to(device) for k, v in enc.items()}

    # -- interface -----------------------------------------------------
    def generate(self, inputs: Any, **kwargs) -> str:
        return self.generate_batch([inputs], **kwargs)[0]

    def generate_batch(self, inputs: Sequence[Any], **kwargs) -> list[str]:
        """Answers in padded batches of ``runtime.batch_size`` inputs."""
        import torch

        model, processor = self._loaded
        tok = getattr(processor, "tokenizer", processor)
        decoding = self._decoding(tok, kwargs)

        def run(enc: Any) -> list[str]:
            with torch.no_grad():
                out = model.generate(**enc, **decoding)
            return [self._answer_text(tok, _new_tokens(row, prompt), prompt)
                    for row, prompt in zip(out, enc["input_ids"])]

        return self._in_batches(list(inputs), run)

    def _in_batches(self, inputs: list[Any], run: "Callable[[Any], list[_R]]") -> "list[_R]":
        """*run* on left-padded batches of *inputs*; results in input order.

        Every input is encoded on its own, the way a single call encodes it,
        and the encodings are stacked (:func:`collate_encodings`), so text and
        multimodal specs take the same path. Inputs are taken a window of four
        batches at a time, so the encodings alive at once stay bounded however
        long the list is (one ``vl_shap`` case asks for hundreds of masked
        images). Within a window, inputs that carry the same tensors (with an
        image, without one) batch together, longest first so a batch pads
        little. On a CUDA out-of-memory error the batch is halved and the run
        continues. Encodings that cannot be stacked (media tensors of different
        shapes) run one input at a time, and so does a multimodal family
        outside :data:`BATCHED_MULTIMODAL_FAMILIES`.
        """
        import torch

        model, processor = self._loaded
        tok = getattr(processor, "tokenizer", processor)
        stacks = (not self.spec.needs_multimodal_encode
                  or self.spec.model_type in BATCHED_MULTIMODAL_FAMILIES)
        size = max(1, int(self.runtime.batch_size)) if stacks else 1
        window = 4 * size
        results: "list[Any]" = [None] * len(inputs)
        for offset in range(0, len(inputs), window):
            encodings = {offset + i: self._encode_any(item)
                         for i, item in enumerate(inputs[offset:offset + window])}
            alike: "dict[frozenset[str], list[int]]" = {}
            for index, enc in encodings.items():
                alike.setdefault(frozenset(enc), []).append(index)
            for group in alike.values():
                group.sort(key=lambda i: -encodings[i]["input_ids"].shape[1])
                stackable, start = True, 0
                while start < len(group):
                    rows = group[start:start + (size if stackable else 1)]
                    batch = encodings[rows[0]]
                    if len(rows) > 1:
                        if tok.pad_token_id is None:
                            tok.pad_token = tok.eos_token
                        batch = collate_encodings([encodings[i] for i in rows], tok.pad_token_id)
                        if batch is None:
                            logger.info("%s: these inputs do not stack into one batch; "
                                        "running them one at a time", self.spec.key)
                            stackable = False
                            continue
                    try:
                        outputs = run(batch)
                    except torch.cuda.OutOfMemoryError:
                        if len(rows) == 1:
                            raise
                        del batch
                        torch.cuda.empty_cache()
                        size = len(rows) // 2
                        logger.warning("%s: out of memory at this batch size; continuing "
                                       "with %d", self.spec.key, size)
                        continue
                    for i, output in zip(rows, outputs):
                        results[i] = output
                    start += len(rows)
        return results

    def _encode_any(self, inputs: Any) -> Any:
        """One input's encoding (a batch of one) on the model's device."""
        model, processor = self._loaded
        if self.spec.needs_multimodal_encode:
            enc, _, _, _ = self._encode_vlm(inputs, model, processor)
        else:
            enc = self._encode(self._as_prompt(inputs))
        enc.pop("token_type_ids", None)  # some VLM processors emit this; generate() rejects it
        return enc

    def _decoding(self, tok: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        """``model.generate`` keyword arguments for one call.

        The call's own *kwargs* win over ``runtime.sampling``, the decoding the
        model is deployed with.
        """
        kwargs = call_sampling(self.runtime.sampling, kwargs)
        # "max_tokens" is the OpenAI-style name FixAgent's judge-proposed L2
        # PipelineSpecs use (see fix_tools._safe_generation_kwargs and the
        # _L2_PROMPT schema); transformers' generate() only recognises
        # max_new_tokens and raises ValueError on an unrecognised kwarg
        # rather than ignoring it, so every call in a judge-proposed
        # pipeline silently failed (caught by run_pipeline's per-call
        # try/except) and every case came back unscoreable. max_new_tokens
        # wins if a caller passes both.
        max_new = kwargs.pop("max_new_tokens", None)
        if max_new is None:
            max_new = kwargs.pop("max_tokens", self.runtime.max_new_tokens)
        else:
            kwargs.pop("max_tokens", None)
        # PipelineSpec uses backend-neutral decoding controls. Translate the
        # two controls that Hugging Face does not accept verbatim instead of
        # letting run_pipeline swallow a ValueError and report 0 coverage.
        temperature = kwargs.get("temperature")
        if kwargs.get("do_sample") is False or (temperature is not None and float(temperature) <= 0.0):
            kwargs["do_sample"] = False
            for name in ("temperature", "top_p", "top_k"):
                kwargs.pop(name, None)
        elif temperature is not None:
            kwargs.setdefault("do_sample", True)
        stop = kwargs.pop("stop", None)
        if stop:
            kwargs["stop_strings"] = stop
            kwargs["tokenizer"] = tok
        return {"max_new_tokens": max_new, **kwargs}

    def logprobs(
        self, inputs: Any, max_new_tokens: int = 64, top_k: int = 5, **kwargs
    ) -> list[TokenLogprob]:
        """Per-output-token logprobs via greedy generate with output_scores."""
        return self.logprobs_batch([inputs], max_new_tokens=max_new_tokens, top_k=top_k)[0]

    def logprobs_batch(
        self, inputs: Sequence[Any], max_new_tokens: int = 64, top_k: int = 5, **kwargs
    ) -> list[list[TokenLogprob]]:
        """:meth:`logprobs` in padded batches of ``runtime.batch_size`` inputs."""
        import torch

        model, processor = self._loaded
        tok = getattr(processor, "tokenizer", processor)
        stop = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        stop_ids = set(stop) if isinstance(stop, (list, tuple)) else {stop}
        ends: dict[str, Any] = {}
        if self._turn_ids is not None:
            # A model that writes several messages per turn: the tokens read are those of
            # its first message. What follows is another message (thinking, a restated
            # answer), which is not this one's continuation.
            stop_ids = {*stop_ids, self._turn_ids[2]} - {None}
            ends = {"eos_token_id": sorted(stop_ids)}

        def run(enc: Any) -> list[list[TokenLogprob]]:
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                    **ends,
                )
            rows: list[list[TokenLogprob]] = []
            for row, prompt in enumerate(enc["input_ids"]):
                gen_ids = _new_tokens(out.sequences[row], prompt).tolist()
                # A row that stopped before the others is padded after its
                # end-of-sequence token; its answer ends with that token.
                ended = next((i + 1 for i, tid in enumerate(gen_ids) if tid in stop_ids),
                             len(gen_ids))
                result: list[TokenLogprob] = []
                for i, score in enumerate(out.scores[:ended]):
                    lp = torch.log_softmax(score[row].float(), dim=-1)
                    tid = gen_ids[i]
                    topk = torch.topk(lp, min(top_k, lp.shape[-1]))
                    top = {tok.decode([int(j)]): float(v)
                           for v, j in zip(topk.values, topk.indices)}
                    result.append(
                        TokenLogprob(token=tok.decode([tid]), logprob=float(lp[tid]), top=top))
                rows.append(result)
            return rows

        return self._in_batches(list(inputs), run)

    def chat(self, messages: list, tools=None) -> ChatTurn:
        """Tool-aware turn via the model's chat template.

        transformers' ``apply_chat_template(tools=...)`` accepts OpenAI-format tool
        schemas and renders them into the prompt; the model emits the call as text
        which the (Qwen/Hermes) codec parses out — so ``raw_tool_calls`` is None.

        Multimodal: messages may carry transformers-style content blocks
        (``{"type": "image", "image": ...}``); on a VLM the images are routed
        through the processor so each block's placeholder tokens line up with
        its pixels — this is what lets the agent loop feed tool-returned crops
        back to the model.
        """
        import torch

        if Capability.TOOL_CALLS not in self.capabilities:
            raise CapabilityError(
                analyzer="chat", model=repr(self), missing={Capability.TOOL_CALLS}
            )
        model, processor = self._loaded
        tok = getattr(processor, "tokenizer", processor)
        images = _collect_message_images(messages) if self.spec.is_vlm else []
        if images:
            try:
                text = processor.apply_chat_template(
                    messages,
                    tools=tools,
                    add_generation_prompt=True,
                    tokenize=False,
                    **self.spec.chat_template_kwargs,
                )
            except (
                TypeError
            ):  # older processors don't take tools= — same jinja template lives on the tokenizer
                text = tok.apply_chat_template(
                    messages,
                    tools=tools,
                    add_generation_prompt=True,
                    tokenize=False,
                    **self.spec.chat_template_kwargs,
                )
            enc = processor(text=[text], images=images, return_tensors="pt")
            enc.pop("token_type_ids", None)  # some VLM processors emit this; generate() rejects it
            enc = enc.to(next(model.parameters()).device)
        else:
            text = tok.apply_chat_template(
                messages,
                tools=tools,
                add_generation_prompt=True,
                tokenize=False,
                **self.spec.chat_template_kwargs,  # e.g. {"enable_thinking": False} for Qwen3
            )
            enc = tok(text, return_tensors="pt").to(next(model.parameters()).device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=self.runtime.max_new_tokens)
        n_in = enc["input_ids"].shape[1]
        new_ids = _new_tokens(out[0], enc["input_ids"][0])
        gen = tok.decode(new_ids, skip_special_tokens=True)
        usage = {"prompt_tokens": int(n_in), "completion_tokens": int(new_ids.shape[0])}
        return ChatTurn(text=gen, raw_tool_calls=None, usage=usage)

    def _encode_vlm(self, inputs, model, processor):
        """Encode an (image/video/audio, text) input and build its TokenTypeMap.

        Despite the name (kept to avoid touching every call site), this is the
        general multimodal encode path: it also carries ``inputs.audio`` for
        omni/audio-only specs. Builds the TokenTypeMap from the processor output
        BEFORE moving to device, using the live config (image_token_id,
        vision_config.spatial_merge_size) + the spec's VisionSpec — so token ids /
        merge sizes are never hard-coded. ``self.spec.vision is None`` (an
        audio-only spec) skips the TokenTypeMap entirely — it is VLM-specific.

        ``inputs.video`` (list of PIL frames) takes priority over ``inputs.image``:
        each frame gets its own ``{"type": "image"}`` content slot so the processor
        inserts a separate image-token block per frame, enabling multi-frame /
        temporal inputs without a native video tower.

        Audio is independent of the image/video branch: any spec with
        ``self.spec.audio is not None`` that receives ``inputs.audio`` gets an
        ``{"type": "audio"}`` content block plus the decoded waveform(s) passed
        through the processor's ``audio=`` kwarg at :data:`AUDIO_SAMPLE_RATE`.
        """
        from evalrx.core.tokentype import build_token_type_map

        tok = getattr(processor, "tokenizer", processor)
        prompt = self._as_prompt(inputs)
        image = getattr(inputs, "image", None) if isinstance(inputs, Inputs) else None
        video = getattr(inputs, "video", None) if isinstance(inputs, Inputs) else None
        audio = getattr(inputs, "audio", None) if isinstance(inputs, Inputs) else None

        if video is not None:
            # Multi-frame path: one <image> placeholder per frame, frames passed in order.
            content = [{"type": "image"} for _ in video] + [{"type": "text", "text": prompt}]
            images = list(video)
        elif image is not None:
            images = list(image) if isinstance(image, (list, tuple)) else [image]
            content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        else:
            content = [{"type": "text", "text": prompt}]
            images = []

        audios: list = []
        if self.spec.audio is not None and audio is not None:
            raw_audios = list(audio) if isinstance(audio, (list, tuple)) else [audio]
            audios = [resolve_audio(a) for a in raw_audios]
            # Audio blocks precede the text block, matching the image/video
            # convention above; order must match the ``audio=`` list below.
            content = [{"type": "audio"} for _ in audios] + content

        if self.spec.model_type == "instructblip":
            if len(images) != 1:
                raise ValueError("InstructBLIP supports exactly one image per request")
            # InstructBLIP has no chat template or decoder image placeholder:
            # its processor returns vision pixels plus an independent Q-Former
            # text sequence.  The latter is what ICD perturbs.  Vicuna-based
            # InstructBLIP expects an explicit answer turn; without it the
            # checkpoint often terminates immediately after echoing the prompt.
            qformer_prompt = prompt
            decoder_prompt = f"Question: {prompt} Answer:"
            enc = processor(images=images[0], text=decoder_prompt, return_tensors="pt")
            # The published ICD implementation gives the Q-Former the raw
            # question while the Vicuna decoder receives its answer template.
            # Override the processor's coupled default to retain that split.
            qformer = processor.qformer_tokenizer(
                qformer_prompt, return_tensors="pt", padding="longest", truncation=True
            )
            enc["qformer_input_ids"] = qformer["input_ids"]
            enc["qformer_attention_mask"] = qformer["attention_mask"]
        else:
            text = processor.apply_chat_template(
                [{"role": "user", "content": content}],
                add_generation_prompt=True,
                tokenize=False,
                **self.spec.chat_template_kwargs,
            ) + self.spec.answer_prefix
            proc_kwargs = {"text": [text], "return_tensors": "pt"}
            if images:
                proc_kwargs["images"] = images
            if audios:
                _check_audio_duration(audios, processor, self.spec.key)
                proc_kwargs["audio"] = audios
                proc_kwargs["sampling_rate"] = AUDIO_SAMPLE_RATE
            enc = processor(**proc_kwargs)
        ttm = (
            build_token_type_map(enc["input_ids"], enc, model.config, self.spec.vision)
            if self.spec.vision is not None
            else None
        )
        enc = enc.to(next(model.parameters()).device)
        ids = enc["input_ids"][0].tolist()
        tokens = [tok.decode([i]) for i in ids]
        return enc, ids, tokens, ttm

    def forward(self, inputs: Any, capture: set[Capability], spec=None) -> Trace:
        import torch

        model, processor = self._loaded
        if self.spec.needs_multimodal_encode:
            enc, token_ids, tokens, ttm = self._encode_vlm(inputs, model, processor)
        else:
            tok = getattr(processor, "tokenizer", processor)
            enc = self._encode(self._as_prompt(inputs))
            token_ids = enc["input_ids"][0].tolist()
            tokens = [tok.decode([t]) for t in token_ids]
            ttm = None

        extras: dict = {"attn_semantics": self.spec.attn_semantics.value}
        if self.spec.loop is not None:
            # hidden_states and attentions below hold one entry per layer EXECUTION, in
            # this order (hidden_states has the embedding output first)
            from evalrx.core.execution import execution_plan
            from evalrx.models.backends.hf.discover import find_decoder_layers

            extras["execution"] = execution_plan(model, len(find_decoder_layers(model)[0])).describe()
        if self.spec.vision is not None:
            image = getattr(inputs, "image", None) if isinstance(inputs, Inputs) else None
            video = getattr(inputs, "video", None) if isinstance(inputs, Inputs) else None
            if image is not None or video is not None:
                _populate_vision_extras(
                    extras, torch.tensor(token_ids), enc, model.config, self.spec.vision
                )
        if self.spec.audio is not None:
            audio = getattr(inputs, "audio", None) if isinstance(inputs, Inputs) else None
            if audio is not None:
                _populate_audio_extras(extras, torch.tensor(token_ids), model.config, self.spec.audio)

        flags = {flag: True for cap, flag in _CAPTURE_FLAGS.items() if cap in capture}
        enc.pop("token_type_ids", None)  # some VLM processors emit this; forward() rejects it
        # GRADIENTS: CaptureSpec.with_grad keeps the graph so a caller can
        # differentiate the returned logits (pair it with to_cpu=False). Default
        # stays no_grad: an attention capture with a live graph costs gigabytes.
        # The graph starts at the decoder: the media encoders run without one
        # unless CaptureSpec.media_grad asks for it (a vision tower's attention
        # over a large image, kept for backward, is tens of GB).
        with_grad = bool(spec is not None and getattr(spec, "with_grad", False))
        media_grad = bool(spec is not None and getattr(spec, "media_grad", False))
        audio_hint = self.spec.audio.audio_tower if self.spec.audio is not None else None
        encoders = media_encoders_without_grad(model, audio_hint) if with_grad and not media_grad else nullcontext()
        with torch.set_grad_enabled(with_grad), encoders:
            outputs = model(**enc, **flags)

        layers = spec.layers if spec is not None else None
        to_cpu = spec.to_cpu if spec is not None else True

        def _maybe_subset(seq):
            return [seq[i] for i in layers] if layers is not None else list(seq)

        def _move(t):
            return t.cpu() if to_cpu else t

        provided: set[Capability] = set()
        attentions = hidden_states = logits = None
        if Capability.ATTENTION in capture:
            if getattr(outputs, "attentions", None) is None:
                raise RuntimeError(
                    f"{self!r}: ATTENTION was requested but the model returned no attentions. "
                    "Load it with attn_implementation='eager' (sdpa/flash silently return None)."
                )
            attentions = [_move(a.squeeze(0)) for a in _maybe_subset(outputs.attentions)]
            provided.add(Capability.ATTENTION)
        if (
            Capability.HIDDEN_STATES in capture
            and getattr(outputs, "hidden_states", None) is not None
        ):
            hidden_states = [_move(h.squeeze(0)) for h in _maybe_subset(outputs.hidden_states)]
            provided.add(Capability.HIDDEN_STATES)
        if Capability.LOGITS in capture:
            logits = _move(outputs.logits.squeeze(0))
            provided.add(Capability.LOGITS)

        return Trace(
            tokens=tokens,
            token_ids=token_ids,
            provided=provided,
            attentions=attentions,
            hidden_states=hidden_states,
            logits=logits,
            token_type_map=ttm,
            extras=extras,
        )

    def __repr__(self) -> str:
        status = "loaded" if self._hf else "lazy"
        return f"HFLocalModel(key={self.spec.key!r}, {status})"


class HFLocalBackend(Backend):
    kind = "hf_local"
    # Superset the backend CAN provide; the actual per-model set is computed in
    # HFLocalModel.__init__ (e.g. TOOL_CALLS only when the spec's template supports it).
    capabilities = frozenset(
        {
            Capability.GENERATE,
            Capability.TOOL_CALLS,
            Capability.LOGITS,
            Capability.LOGPROBS,
            Capability.HIDDEN_STATES,
            Capability.ATTENTION,
            Capability.GRADIENTS,
            Capability.LOOP_PASSES,
            Capability.ROUTING,
        }
    )

    def build(self, spec, runtime: RuntimeConfig) -> HFLocalModel:
        return HFLocalModel(spec, runtime)
