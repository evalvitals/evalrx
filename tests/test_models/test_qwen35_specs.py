"""Qwen3.5 specs: thinking is OFF on every chat-template render.

The two released checkpoints disagree on the template default when
``enable_thinking`` is absent (Qwen3.5-2B: off, Qwen3.5-9B: on), so the specs
send the kwarg explicitly; hf_local / vllm_offline forward
``spec.chat_template_kwargs`` into every ``apply_chat_template`` call.
"""

from __future__ import annotations

import pytest

from evalrx.specs import get_spec

TEXT_KEYS = ("qwen3.5-2b", "qwen3.5-4b", "qwen3.5-9b")


@pytest.mark.parametrize("key", TEXT_KEYS)
def test_text_specs_disable_thinking_explicitly(key):
    spec = get_spec(key)
    assert spec.chat_template_kwargs == {"enable_thinking": False}
    assert spec.is_reasoning and not spec.is_vlm
    assert spec.auto_class == "AutoModelForCausalLM"


@pytest.mark.parametrize("key", TEXT_KEYS)
def test_vl_specs_load_the_same_checkpoint_with_its_vision_tower(key):
    """``<key>-vl``: same repo, vision tower on, image modality offered, thinking
    still off. Module hints follow the Qwen3-VL layout verified on transformers
    5.15 (model.language_model.layers / model.visual.blocks)."""
    text, vl = get_spec(key), get_spec(f"{key}-vl")
    assert vl.hf_repo == text.hf_repo and vl.family == text.family == "qwen3_5"
    assert vl.is_vlm and "image" in vl.modalities and "image" not in text.modalities
    assert vl.auto_class == "AutoModelForImageTextToText"
    assert vl.processor_class == "AutoProcessor"
    assert vl.chat_template_kwargs == {"enable_thinking": False}
    assert vl.attn_semantics is text.attn_semantics
    assert vl.module_paths.decoder_layers == "model.language_model.layers"
    assert vl.module_paths.vision_blocks == "model.visual.blocks"
    assert vl.vision.image_token_id_attr == "image_token_id"
    assert vl.vision.merge_size_attr == "vision_config.spatial_merge_size"
    assert vl.vision.grid_source == "grid_thw"
    assert vl.min_transformers == "5.15.0"


def test_qwen36_moe_specs_share_one_checkpoint_and_locate_its_routers():
    """Qwen3.6-35B-A3B: the Qwen3.5 hybrid stack with a mixture of experts in every layer
    (``qwen3_5_moe``). As for Qwen3.5, the text spec loads the language tower alone and
    ``-vl`` adds the vision tower; both say where a layer keeps its router, which is what
    gives an hf_local handle ``Capability.ROUTING``."""
    from evalrx.core.capability import Capability
    from evalrx.core.spec import AttnSemantics
    from evalrx.models.backends.base import RuntimeConfig
    from evalrx.models.compose import compose

    text, vl = get_spec("qwen3.6-35b-a3b"), get_spec("qwen3.6-35b-a3b-vl")
    assert text.hf_repo == vl.hf_repo == "Qwen/Qwen3.6-35B-A3B"
    assert text.family == vl.family == text.model_type == vl.model_type == "qwen3_5_moe"
    assert text.auto_class == "AutoModelForCausalLM" and vl.auto_class == "AutoModelForImageTextToText"
    assert not text.is_vlm and vl.is_vlm and "image" in vl.modalities and "image" not in text.modalities
    assert text.module_paths.decoder_layers == "model.layers"
    assert vl.module_paths.decoder_layers == "model.language_model.layers"
    assert vl.module_paths.vision_blocks == "model.visual.blocks" and vl.vision.grid_source == "grid_thw"
    for spec in (text, vl):
        assert spec.is_moe and spec.is_reasoning and spec.loop is None
        assert spec.module_paths.router == "mlp.gate" and spec.module_paths.experts == "mlp.experts"
        assert spec.attn_semantics is AttnSemantics.HYBRID_SPARSE
        assert spec.chat_template_kwargs == {"enable_thinking": False}
        capabilities = compose(spec, "hf_local", RuntimeConfig()).capabilities
        assert Capability.ROUTING in capabilities and Capability.LOOP_PASSES not in capabilities
