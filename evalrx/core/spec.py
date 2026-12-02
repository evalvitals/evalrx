"""ModelSpec — backend-orthogonal, per-model identity knowledge.

The key separation this module enforces:

  * **capabilities come from the BACKEND** (api / vllm_offline / hf_local),
  * **model identity comes from the SPEC** (this file).

One ``ModelSpec`` for, say, Qwen3-VL drives an API call, a vLLM batch-scoring
run, *and* an HF-eager attention capture — only the capability set differs.
``compose(spec, backend)`` (see :mod:`evalrx.models.compose`) combines the
two into a :class:`~evalrx.core.model.Model`.

This module is intentionally **dependency-free** (no torch / transformers), so it
imports on the light, pure-API install.  Module *paths* here are HINTS only: the
white-box backend RESOLVES them at load time against ``named_modules()`` rather
than trusting them, because they drift across transformers point-releases and
per-checkpoint wrappers (the doubled-``.model.`` / Llama4-no-``.model`` / v5
fused-experts traps).  Likewise token ids and merge sizes are read from the live
``config`` / processor, never hard-coded as values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class AttnSemantics(str, Enum):
    """What an attention capture actually MEANS for this architecture.

    Prevents an attention analyzer from blindly assuming a dense ``[B,H,Q,K]``
    token-attention matrix when the model uses a compressed/fused attention.
    """

    STANDARD = "standard"      # eager yields a real [B, H, Q, K] token matrix
    MLA_LATENT = "mla_latent"  # DeepSeek / Kimi: materialised in decompressed latent head space
    NONE = "none"              # no usable weights (e.g. fused-only vision tower)
    UNVERIFIED = "unverified"  # e.g. Step3 MFA — probe tensor shape before trusting
    #: Hybrid stacks (Qwen3.5, Qwen3-Next): most layers are linear/SSM attention
    #: with NO query-key matrix, and only every k-th layer is full attention.
    #: Each captured tensor is a real [H, Q, K], but the returned list is SHORTER
    #: than the model's depth and its positions are not layer numbers — read
    #: ``config.text_config.layer_types`` to map them back. Anything that
    #: composes across the stack (attention rollout) is measuring a partial path.
    HYBRID_SPARSE = "hybrid_sparse"


@dataclass(frozen=True)
class ModulePaths:
    """Dotted-attribute HINTS for hooking, relative to the loaded top object.

    ``"{i}"`` marks the decoder-layer index.  These are *starting points* for
    runtime resolution, not ground truth — the hf_local backend discovers the
    real decoder-layer ``ModuleList`` and derives the rest relative to it.
    """

    decoder_layers: Optional[str] = None   # hint, e.g. "model.language_model.layers"
    self_attn: str = "self_attn"           # submodule within a decoder layer
    mlp: str = "mlp"                        # "mlp" | "feed_forward"; dense vs MoE differ
    vision_tower: Optional[str] = None      # VLM only; hint, e.g. "model.visual"
    vision_blocks: Optional[str] = None     # e.g. ".encoder.blocks" — varies a lot per tower
    router: Optional[str] = None            # MoE routing submodule (relative to layer)
    experts: Optional[str] = None           # MoE experts; ModuleList OR fused param (v5)


@dataclass(frozen=True)
class VisionSpec:
    """VLM-only knowledge for locating image tokens and rebuilding the patch grid.

    Every field is a HINT or a *config attribute name* — never a baked value —
    because image-token ids differ across checkpoints (GLM-4.5V 151363 vs
    GLM-4.1V 151343) and configs name them differently (``image_token_id`` /
    ``image_token_index`` / ``media_placeholder_token_id``).
    """

    # name of the config attribute holding the per-patch placeholder token id:
    image_token_id_attr: str = "image_token_id"
    # name of the config path holding the spatial merge size (None -> not applicable):
    merge_size_attr: Optional[str] = "vision_config.spatial_merge_size"
    grid_source: str = "grid_thw"           # "grid_thw" | "grid_hw" | "fixed"
    fixed_tokens_per_tile: Optional[int] = None
    prefer_mm_token_type_ids: bool = True    # cleanest source of truth when emitted


@dataclass(frozen=True)
class AudioSpec:
    """Omni-only knowledge for locating audio tokens (Stage-2 white-box capture).

    Symmetric to :class:`VisionSpec`: every field is a HINT or a *config attribute
    name*, never a baked value, because audio placeholder ids and tower paths drift
    across checkpoints (Qwen3-Omni's ``thinker.audio_tower`` vs others).  Its mere
    presence on a spec declares the ``"audio"`` modality; the white-box audio-token
    map that mirrors :class:`~evalrx.core.tokentype.TokenTypeMap` is Stage-2.
    """

    # name of the config attribute holding the per-frame audio placeholder token id:
    audio_token_id_attr: str = "audio_token_id"
    audio_tower: Optional[str] = None        # hooking HINT, e.g. "thinker.audio_tower"
    # Qwen3-Omni: whether a video's own audio track is fed alongside its frames
    # (kept consistent between preprocessing and generation by the processor).
    use_audio_in_video: bool = True


@dataclass(frozen=True)
class JaxSpec:
    """How a spec's weights run under the ``jax_local`` backend.

    Identity stays on :class:`ModelSpec` (family, modalities, chat-template
    kwargs, caveats); this block only says where the JAX weights live and which
    adapter drives them, mirroring the :class:`VisionSpec` / :class:`AudioSpec`
    pattern. ``adapter`` is an import string ``"pkg.module:factory"``; the
    factory is called as ``factory(spec, runtime)`` and returns an object that
    satisfies :class:`evalrx.models.backends.jax.protocol.JaxModelAdapter`. Design notes:
    ``docs/design_jax_backend.md``.
    """

    framework: str                          # "gemma" | "flax_linen" | "flax_nnx" | "maxtext" | "custom"
    checkpoint: str                         # Orbax dir (gs:// or local), Kaggle handle, or safetensors path
    tokenizer: str                          # SentencePiece model (gs:// or local) or an HF tokenizer id
    adapter: str                            # e.g. "evalrx.models.backends.jax.adapters.gemma:make_adapter"
    model_class: str = ""                   # framework class, e.g. "Gemma4_E2B" (gemma library)
    reference_attention: bool = True        # materialise (H,S,S) probabilities -> ATTENTION; False = fused kernels
    sharding: dict = field(default_factory=dict)   # {"strategy": "auto" | "fsdp" | "single"}; empty = "auto"


@dataclass(frozen=True)
class TurnSpec:
    """A model that writes several messages per turn, each closed by one token (Inkling 2:
    thinking messages and text messages). ``hf_local`` then returns the content of the
    turn's last answer message instead of the whole turn as one text."""

    message_open: str   # the token that opens every message
    answer_open: str    # the token after which an answer message's content starts
    message_end: str    # the token that closes every message


@dataclass(frozen=True)
class LoopSpec:
    """A weight-tied ("looped") decoder: one block of layers runs several times per token.

    Its presence on a spec declares the architecture. As everywhere in this
    module the fields are config attribute NAMES and hints, never baked values:
    the backend reads the pass count and the block's bounds off the live config.
    ``passes_attr`` is the knob a run may turn (``RuntimeConfig.arch["loop_passes"]``,
    checked against ``choices``). The block's bounds are for the white-box side,
    which has to tell which layer runs at which step of a forward pass: a looped
    model returns one hidden state and one attention map per layer EXECUTION,
    and a hook on a looped layer fires once per pass.
    """

    passes_attr: str                          # config path of the pass count, e.g. "text_config.loop_num_passes"
    choices: tuple[int, ...]                  # pass counts the checkpoint may run with
    trained: tuple[int, ...] = ()             # pass counts its card says it was trained at; () = the card does not say
    start_attr: Optional[str] = None          # config path: index of the first looped layer
    end_attr: Optional[str] = None            # config path: one past the last looped layer ...
    length_attr: Optional[str] = None         # ... or the number of looped layers, whichever the config has
    carry: str = ""                           # how one pass hands its state to the next (a note for readers)

    @property
    def variable(self) -> bool:
        """More than one pass count to choose from (a fixed-pass checkpoint has no knob)."""
        return len(self.choices) > 1


@dataclass(frozen=True)
class ModelSpec:
    """Per-model identity, reused across every backend.

    Holds NO capabilities — those are the backend's.  Modality is declared by the
    *components present*, not a class fork: ``vision`` adds ``"image"``, ``audio``
    adds ``"audio"``, ``video`` adds ``"video"`` (an omni model simply carries more
    than one).  Pure-LLM specs leave them unset (no TokenTypeMap).  Closed models
    set ``api_only``.
    """

    key: str                                  # registry key, e.g. "qwen3-vl-8b-instruct"
    family: str                               # "qwen3_vl" | "deepseek_v3" | ...
    model_type: str                           # config.model_type (used to branch)
    hf_repo: str = ""                         # "" for closed/api-only models
    auto_class: str = "AutoModelForCausalLM"  # or "AutoModelForImageTextToText"
    trust_remote_code: bool = False
    min_transformers: str = "4.51.0"
    processor_class: str = "AutoProcessor"    # "AutoTokenizer" for text-only
    chat_template_kwargs: dict = field(default_factory=dict)
    is_moe: bool = False
    is_reasoning: bool = False                # emits <think>...</think>
    tool_calling: bool = False                # chat template renders tools -> grants TOOL_CALLS on local backends
    eager_required_for_attn: bool = True
    attn_semantics: AttnSemantics = AttnSemantics.STANDARD
    module_paths: Optional[ModulePaths] = None  # None -> rely fully on discovery
    vision: Optional[VisionSpec] = None        # not None -> "image" modality
    audio: Optional[AudioSpec] = None          # not None -> "audio" modality (omni)
    video: bool = False                         # True -> "video" modality (omni)
    jax: Optional["JaxSpec"] = None            # not None -> runnable on the jax_local backend
    loop: Optional["LoopSpec"] = None          # not None -> a block of layers runs several times per token
    #: Text appended to the rendered generation prompt (hf_local, generate /
    #: logprobs / forward; not the tool-calling ``chat``). For a model whose
    #: template has no thinking switch: the prompt then opens the answer
    #: itself, so the first generated token is the first answer token.
    answer_prefix: str = ""
    #: Token strings that close the answer ``answer_prefix`` opens: generation stops on
    #: them as well as on the checkpoint's own end tokens. Read only with a prefix.
    answer_stop: tuple[str, ...] = ()
    #: Not None -> the model writes several messages per turn; see :class:`TurnSpec`.
    turn: Optional["TurnSpec"] = None
    #: Reserved, not read yet: import string ``"pkg.module:factory"`` of a decoder-stack
    #: adapter for an architecture the generic white-box access cannot lay out (several
    #: residual copies per position, layers that are not one module each), in the manner
    #: of ``JaxSpec.adapter``.
    stack_adapter: Optional[str] = None
    api_only: bool = False                      # closed weights -> only the api backend
    caveats: tuple[str, ...] = ()               # honest, human-readable gotchas

    @property
    def is_vlm(self) -> bool:
        """Carries a vision tower — drives the image-token forward path."""
        return self.vision is not None

    @property
    def is_omni(self) -> bool:
        """Handles audio and/or video on top of text (and usually image)."""
        return self.audio is not None or self.video

    @property
    def needs_multimodal_encode(self) -> bool:
        """True when the backend must route through the (image/video/audio) encoder.

        Distinct from ``is_vlm`` alone so an audio-only spec (``vision is
        None``, e.g. the Qwen3-Omni captioner or a Qwen2-Audio spec) still
        takes the multimodal encode path in the backend instead of falling
        through to the plain-text tokenizer and silently dropping its audio.
        """
        return self.vision is not None or self.audio is not None

    @property
    def modalities(self) -> frozenset[str]:
        """Modalities derived from the components present (analyzers match on this)."""
        mods = {"text"}
        if self.vision is not None:
            mods.add("image")
        if self.audio is not None:
            mods.add("audio")
        if self.video:
            mods.add("video")
        return frozenset(mods)

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        kind = "Omni" if self.is_omni else ("VLM" if self.is_vlm else "LLM")
        tag = " api-only" if self.api_only else ""
        return f"ModelSpec({self.key!r}, {kind}, family={self.family}{tag})"
