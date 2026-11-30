"""A random-init, CPU-sized Qwen-VL behind the evalrx ``Model`` contract.

The write-side analyzers (attention knockout, causal tracing, gradient
attribution) act on a live torch module, which ``FakeModel`` does not have.
``TinyVLM`` is the smallest thing that is real where it matters: a genuine
transformers Qwen2.5-VL / Qwen3-VL (vision tower, M-RoPE, merged image tokens,
DeepStack for Qwen3-VL) with a few thousand parameters, fed through a
``forward`` that fills a ``Trace`` the way ``hf_local`` does — image-token
positions in a TokenTypeMap, logits, optional attentions/hidden states, and
gradients when ``CaptureSpec.with_grad`` asks for them.

Hybrid stacks (softmax + gated-delta-rule linear attention):

* ``"qwen3_5"`` — a real Qwen3.5 VLM; needs transformers 5 (skipped on 4.x,
  see :data:`HAS_QWEN3_5`);
* ``"qwen3_5_moe"`` — the same stack with a mixture of experts in every layer
  (Qwen3.6-35B-A3B's class; transformers 5, see :data:`HAS_QWEN3_5_MOE`);
* ``"qwen3_next"`` — the same layer kinds as a text-only model (transformers
  4.57+): an image is represented by its 16 placeholder tokens with no pixels,
  which is all the analyzers' position logic needs.

A looped stack:

* ``"dory"`` — a real Dory (transformers 5.24+, see :data:`HAS_DORY`): 6 layer
  modules = 2 input + 2 recurrent + 2 output, the recurrent block run 3 times,
  so a forward makes 10 layer executions. Text-only, images as placeholder
  tokens like ``"qwen3_next"``. The module carries the ``LoopSpec`` mark the
  ``hf_local`` backend leaves, and the handle has the pass-count knob.
* ``"inkling2_loop"`` — a real Inkling 2 loop text model (transformers 5.24+,
  see :data:`HAS_INKLING_LOOP`): 6 layer modules, layers 2 and 3 looped 3 times
  (10 layer executions), 1 to 5 passes. Every layer is a mixture of experts
  (8 experts, 2 per token) and reads block states and messages besides its
  hidden state (``_internals/carried.py``). One block boundary per pass, so a
  pass leaves the next one its last hidden state only.
* ``"inkling2_loop_deep"`` (:data:`INKLING_DEEP`) — the same with 8 layer
  modules and layers 2 to 5 looped: two block boundaries per pass, so a pass
  also leaves the next one a block state. Not in :data:`LOOPED_FAMILIES`; the
  tests of the block-state carry ask for it by name.

Mixture-of-experts stacks (:data:`MOE_FAMILIES`): ``"inkling2_loop"``,
``"qwen3_moe"`` (a plain Qwen3-MoE text model, 8 experts, 2 per token) and
``"qwen3_5_moe"`` (8 experts, 2 per token, plus the shared expert every token
passes). Their handles carry ``Capability.ROUTING`` and the router's path, as ``hf_local``
does for a spec with ``is_moe``.

Images are 16×16 PIL images: 8×8 patches of 2 px, merged 2×2 → 16 image tokens.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import transformers

from evalrx.core.capability import Capability
from evalrx.core.case import Inputs
from evalrx.core.execution import execution_plan, mark_looped
from evalrx.core.model import Model, Trace
from evalrx.core.spec import AttnSemantics, LoopSpec
from evalrx.core.tokentype import TokenTypeMap
from evalrx.models.backends.hf._util import media_encoders_without_grad

IMAGE_TOKEN, VIDEO_TOKEN, VSTART, VEND = 100, 101, 102, 103
VOCAB = 128
IMG_PX, PATCH, MERGE = 16, 2, 2
GRID = IMG_PX // PATCH          # 8 patches per side
TOKENS_SIDE = GRID // MERGE     # 4 merged tokens per side → 16 image tokens

HAS_QWEN3_5 = hasattr(transformers, "Qwen3_5ForConditionalGeneration")
#: Families whose stack mixes softmax and linear attention.
HAS_QWEN3_5_MOE = hasattr(transformers, "Qwen3_5MoeForConditionalGeneration")
HYBRID_FAMILIES = (("qwen3_next",) + (("qwen3_5",) if HAS_QWEN3_5 else ())
                   + (("qwen3_5_moe",) if HAS_QWEN3_5_MOE else ()))
HAS_DORY = hasattr(transformers, "DoryForCausalLM")
HAS_INKLING_LOOP = hasattr(transformers, "Inkling2LoopForCausalLM")
#: Families whose stack loops over a block of its layers.
LOOPED_FAMILIES = (("dory",) if HAS_DORY else ()) + (("inkling2_loop",) if HAS_INKLING_LOOP else ())
#: Families whose layers route each token to a few of several experts.
MOE_FAMILIES = (("qwen3_moe",) + (("qwen3_5_moe",) if HAS_QWEN3_5_MOE else ())
                + (("inkling2_loop",) if HAS_INKLING_LOOP else ()))
#: Families without a vision tower: images enter as placeholder tokens only.
TEXT_ONLY_FAMILIES = ("qwen3_next", "dory", "inkling2_loop", "qwen3_moe")
#: The tiny Dory's loop layout, as the registered spec declares it.
DORY_LOOP = LoopSpec(passes_attr="n_recurrent_loops", choices=(1, 2, 3, 4), start_attr="n_input_layers",
                     length_attr="n_recurrent_layers")
#: The tiny Inkling 2 loop's (the text model's own config, so no ``text_config.`` prefix).
INKLING_LOOP = LoopSpec(passes_attr="loop_num_passes", choices=(1, 2, 3, 4, 5), start_attr="loop_layer_index_start",
                        end_attr="loop_layer_index_end")
#: A second tiny Inkling 2 loop whose looped block spans two block boundaries.
INKLING_DEEP = "inkling2_loop_deep"
LOOPS = {"dory": DORY_LOOP, "inkling2_loop": INKLING_LOOP, INKLING_DEEP: INKLING_LOOP}


def _family(family: str) -> str:
    """The family whose traits (looped, MoE, text-only) a variant shares."""
    return "inkling2_loop" if family == INKLING_DEEP else family

# These models are tiny; on a many-core box torch's default one-thread-per-core
# turns every matmul into scheduling contention (minutes instead of seconds).
torch.set_num_threads(min(torch.get_num_threads(), 4))


class CharTokenizer:
    """Maps characters onto ids 1..90 — enough for the gold-target path."""

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        return {"input_ids": [ord(c) % 90 + 1 for c in text]}


def _build(family: str) -> Any:
    vision = dict(depth=2, hidden_size=16, intermediate_size=32, num_heads=2, in_channels=3,
                  patch_size=PATCH, spatial_merge_size=MERGE, temporal_patch_size=2,
                  out_hidden_size=32)
    text = dict(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    ids = dict(image_token_id=IMAGE_TOKEN, video_token_id=VIDEO_TOKEN,
               vision_start_token_id=VSTART, vision_end_token_id=VEND)
    torch.manual_seed(0)
    if family == "qwen2_5_vl":
        vision.update(window_size=8, fullatt_block_indexes=[1])
        text.update(rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]})
        cfg = transformers.Qwen2_5_VLConfig(vision_config=vision, text_config=text, **ids)
        cls = transformers.Qwen2_5_VLForConditionalGeneration
    elif family == "qwen3_vl":
        vision.update(num_position_embeddings=64, deepstack_visual_indexes=[0, 1])
        text.update(head_dim=8, rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2],
                                              "mrope_interleaved": True})
        cfg = transformers.Qwen3VLConfig(vision_config=vision, text_config=text, **ids)
        cls = transformers.Qwen3VLForConditionalGeneration
    elif family in ("qwen3_5", "qwen3_5_moe"):
        vision.update(num_position_embeddings=64)
        text.update(head_dim=16, layer_types=["linear_attention", "linear_attention", "full_attention"] * 2,
                    linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=8,
                    linear_value_head_dim=8, linear_conv_kernel_dim=4,
                    rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                     "mrope_section": [2, 1, 1], "mrope_interleaved": True,
                                     "partial_rotary_factor": 0.5})
        if family == "qwen3_5":
            cfg = transformers.Qwen3_5Config(vision_config=vision, text_config=text, **ids)
            cls = transformers.Qwen3_5ForConditionalGeneration
        else:
            del text["intermediate_size"]      # every MLP is a mixture of experts
            text.update(moe_intermediate_size=16, shared_expert_intermediate_size=16, num_experts=8,
                        num_experts_per_tok=2)
            cfg = transformers.Qwen3_5MoeConfig(vision_config=vision, text_config=text, **ids)
            cls = transformers.Qwen3_5MoeForConditionalGeneration
    elif family == "qwen3_next":
        cfg = transformers.Qwen3NextConfig(
            **text, head_dim=8, full_attention_interval=3, linear_num_value_heads=4,
            linear_num_key_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
            linear_conv_kernel_dim=4, mlp_only_layers=list(range(6)), num_experts=2,
            num_experts_per_tok=1)
        cls = transformers.Qwen3NextForCausalLM
    elif family == "dory":
        cfg = transformers.DoryConfig(
            vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
            n_input_layers=2, n_output_layers=2, n_recurrent_loops=3, sliding_window=64,
            pad_token_id=0, bos_token_id=1, eos_token_id=2)
        module = transformers.DoryForCausalLM(cfg).eval()
        module.config._attn_implementation = "eager"
        mark_looped(module, DORY_LOOP)
        return module
    elif family in ("inkling2_loop", INKLING_DEEP):
        n_layers, loop_end = (8, 6) if family == INKLING_DEEP else (6, 4)
        cfg = transformers.Inkling2LoopTextConfig(
            vocab_size=VOCAB, unpadded_vocab_size=VOCAB, hidden_size=32, num_hidden_layers=n_layers,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, swa_num_attention_heads=4,
            swa_num_key_value_heads=2, swa_head_dim=8, sliding_window_size=64, d_rel=4, rel_extent=64,
            max_position_embeddings=512, moe_intermediate_size=16, n_routed_experts=8, num_experts_per_tok=2,
            n_layers_per_attn_res_block=2, loop_layer_index_start=2, loop_layer_index_end=loop_end, loop_num_passes=3,
            loop_gate_rank=4, pad_token_id=0, bos_token_id=1, eos_token_id=2)
        module = transformers.Inkling2LoopForCausalLM(cfg).eval()
        # The default init leaves some of the loop's gates at zero, so a later pass would
        # repeat the first one. Every parameter gets noise: the passes then differ.
        generator = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.add_(0.2 * torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype))
        module.config._attn_implementation = "eager"
        mark_looped(module, INKLING_LOOP)
        return module
    elif family == "qwen3_moe":
        cfg = transformers.Qwen3MoeConfig(
            **text, head_dim=8, moe_intermediate_size=16, num_experts=8, num_experts_per_tok=2,
            decoder_sparse_step=1, norm_topk_prob=True)
        cls = transformers.Qwen3MoeForCausalLM
    else:  # pragma: no cover - test helper misuse
        raise ValueError(family)
    return cls._from_config(cfg, attn_implementation="eager").eval()


def _accepts(module: Any, name: str) -> bool:
    import inspect

    return name in inspect.signature(module.forward).parameters


def _pixel_values(image: Any) -> torch.Tensor:
    """16×16 RGB → (64 patches, 3·2·2·2) in the processor's merge-window order."""
    arr = np.asarray(image.convert("RGB").resize((IMG_PX, IMG_PX)), dtype=np.float32) / 127.5 - 1.0
    x = torch.from_numpy(arr).permute(2, 0, 1)                          # (3, 16, 16)
    x = x.reshape(3, TOKENS_SIDE, MERGE, PATCH, TOKENS_SIDE, MERGE, PATCH)
    x = x.permute(1, 4, 2, 5, 0, 3, 6)                                  # (gh, gw, mh, mw, c, ph, pw)
    x = x.reshape(GRID * GRID, 3, PATCH, PATCH)
    x = torch.stack([x, x], dim=2)                                      # temporal patch of 2
    return x.reshape(GRID * GRID, 3 * 2 * PATCH * PATCH)


class TinyVLM(Model):
    """Tiny Qwen-VL under the ``Model`` contract (see module docstring)."""

    def __init__(self, family: str = "qwen2_5_vl",
                 attn_semantics: AttnSemantics = AttnSemantics.STANDARD,
                 gradients: bool = True) -> None:
        caps = {Capability.GENERATE, Capability.LOGITS, Capability.ATTENTION,
                Capability.HIDDEN_STATES}
        if gradients:
            caps.add(Capability.GRADIENTS)
        if _family(family) in LOOPED_FAMILIES:
            caps.add(Capability.LOOP_PASSES)
        if _family(family) in MOE_FAMILIES:
            caps.add(Capability.ROUTING)
        self.capabilities = frozenset(caps)
        self.modalities = frozenset({"text", "image"})
        if family in HYBRID_FAMILIES and attn_semantics is AttnSemantics.STANDARD:
            attn_semantics = AttnSemantics.HYBRID_SPARSE  # what the real specs declare
        self.family = family
        self.spec = SimpleNamespace(key=f"tiny-{family}", attn_semantics=attn_semantics,
                                    module_paths=SimpleNamespace(
                                        router="mlp.gate" if _family(family) in MOE_FAMILIES else None))
        self._hf = (_build(family), CharTokenizer())
        self.n_forwards = 0

    @property
    def _loaded(self):
        return self._hf

    def generate(self, inputs: Any, **kwargs: Any) -> str:
        return "x"

    # -- the pass count of a looped family (what hf_local offers on a LoopSpec) --
    def loop_choices(self) -> tuple:
        return LOOPS[self.family].choices if _family(self.family) in LOOPED_FAMILIES else ()

    def loop_passes(self) -> "int | None":
        if _family(self.family) not in LOOPED_FAMILIES:
            return None
        return getattr(self._hf[0].config, LOOPS[self.family].passes_attr)

    @contextmanager
    def at_loop_passes(self, passes: int):
        config, name = self._hf[0].config, LOOPS[self.family].passes_attr
        before = getattr(config, name)
        setattr(config, name, passes)
        try:
            yield
        finally:
            setattr(config, name, before)

    def unembed_weight(self):
        head = self._hf[0].get_output_embeddings()
        scale = getattr(head, "logit_scale", None)       # Dory: a per-token logit scale, as hf_local folds it in
        if scale is None:
            return head.weight
        return head.weight.float() * (scale.float() * head.logit_scale_factor)[:, None]

    def final_norm(self):
        from evalrx.models.backends.hf.discover import get_final_norm

        return get_final_norm(self._hf[0])

    def forward(self, inputs: Any, capture: "set[Capability]", spec: Any = None) -> Trace:
        module = self._hf[0]
        self.n_forwards += 1
        prompt = inputs.prompt if isinstance(inputs, Inputs) else str(inputs)
        image = getattr(inputs, "image", None) if isinstance(inputs, Inputs) else None
        text_ids = [ord(c) % 90 + 1 for c in prompt[:24]] or [1]
        enc: dict = {}
        if image is not None:
            n_img = TOKENS_SIDE * TOKENS_SIDE
            ids = [1, 2, VSTART] + [IMAGE_TOKEN] * n_img + [VEND] + text_ids
            if _family(self.family) not in TEXT_ONLY_FAMILIES:
                enc["pixel_values"] = _pixel_values(image)
                enc["image_grid_thw"] = torch.tensor([[1, GRID, GRID]])
            image_pos = list(range(3, 3 + n_img))
            grids = [(1, TOKENS_SIDE, TOKENS_SIDE)]
            patches = [(0, 0, r, c) for r in range(TOKENS_SIDE) for c in range(TOKENS_SIDE)]
        else:
            ids = [1, 2] + text_ids
            image_pos, grids, patches = [], [], []
        enc["input_ids"] = torch.tensor([ids])
        if "pixel_values" in enc and _accepts(module, "mm_token_type_ids"):
            # transformers 5 computes M-RoPE from this processor output and
            # refuses image inputs without it; 4.x models do not take it.
            enc["mm_token_type_ids"] = (enc["input_ids"] == IMAGE_TOKEN).long()
        with_grad = bool(spec is not None and getattr(spec, "with_grad", False))
        encoders = media_encoders_without_grad(module) if with_grad else nullcontext()
        with torch.set_grad_enabled(with_grad), encoders:
            out = module(**enc, output_attentions=Capability.ATTENTION in capture,
                         output_hidden_states=Capability.HIDDEN_STATES in capture)
        img_set = set(image_pos)
        ttm = TokenTypeMap(seq_len=len(ids), image_pos=image_pos,
                           text_pos=[i for i in range(len(ids)) if i not in img_set],
                           grids=grids, patches=patches, image_token_id=IMAGE_TOKEN)
        extras: dict = {"attn_semantics": self.spec.attn_semantics.value}
        if _family(self.family) in LOOPED_FAMILIES:
            extras["execution"] = execution_plan(module, len(module.model.layers)).describe()
        if image_pos:
            extras["image_token_mask"] = torch.tensor(ids) == IMAGE_TOKEN
            extras["image_spatial_shape"] = (TOKENS_SIDE, TOKENS_SIDE)
        provided = {Capability.LOGITS}
        trace = Trace(tokens=[f"t{i}" for i in ids], token_ids=ids, provided=provided,
                      logits=out.logits[0], token_type_map=ttm, extras=extras)
        if Capability.ATTENTION in capture:
            trace.attentions = [a[0] for a in out.attentions]
            provided.add(Capability.ATTENTION)
        if Capability.HIDDEN_STATES in capture:
            trace.hidden_states = [h[0] for h in out.hidden_states]
            provided.add(Capability.HIDDEN_STATES)
        return trace

    def __repr__(self) -> str:
        return f"TinyVLM({self.spec.key})"


def image(seed: int = 0) -> Any:
    """A deterministic 16×16 RGB test image."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (IMG_PX, IMG_PX, 3), dtype=np.uint8), mode="RGB")
