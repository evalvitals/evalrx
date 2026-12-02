"""Looped transformers on hf_local: the specs, the pass-count knob, the answer prefix.

A looped model runs one block of layers several times per token and reads the
number of passes from its config at every forward. What is pinned here:

* the three registered specs say where that count lives and which counts exist;
* ``RuntimeConfig.arch["loop_passes"]`` is checked before any weight is read and
  written into the loaded config; ``at_loop_passes`` changes it for a block of
  calls and restores it, also when the block raises;
* a spec's ``answer_prefix`` ends every rendered prompt on both encode paths, and
  its ``answer_stop`` tokens end the generation;
* a spec with a ``turn`` answers with the last answer message of the generated turn;
* a looped spec grants the capture capabilities (a forward returns one hidden
  state per layer EXECUTION; ``tests/test_analyzers/test_sites.py`` pins how the
  white-box access addresses them and which analyzers may run).

The last test builds the real Dory class at toy size (transformers >= 5.24).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from evalrx.core.analyzer import looped_stack_gap  # noqa: E402
from evalrx.core.capability import Capability, CapabilityError  # noqa: E402
from evalrx.core.case import Inputs  # noqa: E402
from evalrx.core.registry import registry  # noqa: E402
from evalrx.core.spec import AttnSemantics, LoopSpec, ModelSpec, TurnSpec, VisionSpec  # noqa: E402
from evalrx.models.backends.base import RuntimeConfig  # noqa: E402
from evalrx.models.backends.hf._util import last_answer_message  # noqa: E402
from evalrx.models.backends.hf.model import BATCHED_MULTIMODAL_FAMILIES, HFLocalModel  # noqa: E402
from evalrx.models.compose import compose  # noqa: E402
from evalrx.specs import get_spec  # noqa: E402
from tests.test_models.test_hf_local_chat_template import _MMModel, _Model, _Proc, _Tok  # noqa: E402

WHITEBOX = {Capability.ATTENTION, Capability.HIDDEN_STATES, Capability.LOGITS, Capability.GRADIENTS}


# -- the registered specs ---------------------------------------------------------------


def test_dory_is_a_text_spec_with_one_to_four_loops():
    spec = get_spec("dory1.0-4b")
    assert spec.hf_repo == "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
    assert spec.model_type == "dory" and spec.min_transformers == "5.24.0"
    assert spec.auto_class == "AutoModelForCausalLM" and spec.processor_class == "AutoTokenizer"
    assert spec.modalities == frozenset({"text"}) and not spec.trust_remote_code
    assert spec.chat_template_kwargs == {"enable_thinking": False} and spec.answer_prefix == ""
    assert spec.loop.passes_attr == "n_recurrent_loops" and spec.loop.choices == (1, 2, 3, 4)
    assert spec.loop.start_attr == "n_input_layers" and spec.loop.length_attr == "n_recurrent_layers"
    assert spec.loop.trained == () and spec.loop.variable   # the card names no training counts
    assert spec.module_paths.decoder_layers == "model.layers"
    assert spec.attn_semantics is AttnSemantics.STANDARD      # checked with the attention tap on the checkpoint


def test_the_two_inkling_loop_checkpoints_share_a_spec_shape_and_differ_in_their_counts():
    varloop, mini = get_spec("tml-d24-varloop"), get_spec("inkling-2-mini")
    assert varloop.hf_repo == "thinkingmachines/TML-d24-varloop-research"
    assert mini.hf_repo == "thinkingmachines/Inkling-2-Mini"
    for spec in (varloop, mini):
        assert spec.family == spec.model_type == "inkling2_loop" and spec.min_transformers == "5.24.0"
        assert spec.auto_class == "AutoModelForMultimodalLM" and spec.processor_class == "AutoProcessor"
        assert spec.modalities == frozenset({"text", "image"}) and spec.is_moe
        assert spec.loop.passes_attr == "text_config.loop_num_passes"
        assert (spec.loop.start_attr, spec.loop.end_attr) == ("text_config.loop_layer_index_start",
                                                              "text_config.loop_layer_index_end")
        assert spec.module_paths.decoder_layers == "model.language_model.layers"
        assert (spec.module_paths.router, spec.module_paths.experts) == ("mlp.gate", "mlp.experts")
        assert spec.vision.image_token_id_attr == "image_token_id" and spec.vision.grid_source == "grid_thw"
        # direct answers: the prompt opens a text message; the turn runs to its end and the
        # answer is its last text message
        assert spec.chat_template_kwargs == {"reasoning_effort": "none"}
        assert spec.answer_prefix == "<|message_model|><|content_text|>" and spec.answer_stop == ()
        assert spec.turn == TurnSpec(message_open="<|message_model|>", answer_open="<|content_text|>",
                                     message_end="<|end_message|>")
        assert spec.answer_prefix == spec.turn.message_open + spec.turn.answer_open
        assert spec.attn_semantics is AttnSemantics.UNVERIFIED
        # padded batches were checked against single inputs on the varloop checkpoint
        assert spec.model_type in BATCHED_MULTIMODAL_FAMILIES
    assert varloop.loop.choices == varloop.loop.trained == (1, 2, 3, 4, 5) and varloop.loop.variable
    assert mini.loop.choices == (3,) and not mini.loop.variable


@pytest.mark.parametrize("key,settable", [("dory1.0-4b", True), ("tml-d24-varloop", True), ("inkling-2-mini", False)])
def test_a_looped_spec_offers_the_pass_count_and_the_capture(key, settable):
    model = compose(get_spec(key), "hf_local", RuntimeConfig())
    assert (Capability.LOOP_PASSES in model.capabilities) is settable
    assert WHITEBOX <= model.capabilities
    assert {Capability.GENERATE, Capability.LOGPROBS} <= model.capabilities
    assert model.loop_choices() == get_spec(key).loop.choices
    # a white-box analyzer that does not address execution steps is refused all the same
    closed = registry.analyzers.get("head_attribution")
    assert not closed.execution_steps and "sum of those writes" in looped_stack_gap(closed, model)
    assert looped_stack_gap(registry.analyzers.get("patchscope"), model) is None
    assert "head_attribution" not in registry.analyzers.names_compatible_with(model)


def test_a_spec_without_a_loop_block_is_unchanged():
    model = compose(get_spec("qwen3.5-2b"), "hf_local", RuntimeConfig())
    assert WHITEBOX <= model.capabilities and Capability.LOOP_PASSES not in model.capabilities
    assert model.loop_choices() == () and get_spec("qwen3.5-2b").loop is None
    assert get_spec("qwen3.5-2b").answer_prefix == "" and get_spec("qwen3.5-2b").answer_stop == ()
    assert get_spec("qwen3.5-2b").turn is None and get_spec("dory1.0-4b").turn is None


def test_arch_settings_are_checked_before_any_weight_is_read():
    dory = get_spec("dory1.0-4b")
    with pytest.raises(ValueError, match=r"must be one of \[1, 2, 3, 4\]; got 7"):
        compose(dory, "hf_local", RuntimeConfig(arch={"loop_passes": 7}))
    with pytest.raises(ValueError, match="must be one of"):
        compose(dory, "hf_local", RuntimeConfig(arch={"loop_passes": True}))
    with pytest.raises(ValueError, match="unknown runtime.arch keys"):
        compose(dory, "hf_local", RuntimeConfig(arch={"n_loops": 2}))
    with pytest.raises(ValueError, match="not a looped model"):
        compose(get_spec("qwen3.5-2b"), "hf_local", RuntimeConfig(arch={"loop_passes": 2}))
    with pytest.raises(ValueError, match=r"must be one of \[3\]"):
        compose(get_spec("inkling-2-mini"), "hf_local", RuntimeConfig(arch={"loop_passes": 2}))
    assert compose(dory, "hf_local", RuntimeConfig(arch={"loop_passes": 4}))._hf is None   # still lazy


# -- the knob on a loaded model ----------------------------------------------------------


class _LoopTok(_Tok):
    unk_token_id = 0
    pad_token_id = 0
    vocab = {"<end>": 41}

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token, self.unk_token_id)


class _LoopModel(_Model):
    """Records the pass count in force at each generate call."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.generation_config = SimpleNamespace(eos_token_id=7)
        self.seen: list[int] = []

    def _passes(self):
        text = getattr(self.config, "text_config", None)
        return text.loop_num_passes if text is not None else self.config.n_recurrent_loops

    def generate(self, **kwargs):
        self.seen.append(self._passes())
        return super().generate(**kwargs)


def _loop_spec(**kw):
    kw.setdefault("loop", LoopSpec(passes_attr="n_recurrent_loops", choices=(1, 2, 3, 4)))
    return ModelSpec(key="fake-loop", family="fake", model_type="fake", hf_repo="fake/loop",
                     auto_class="AutoModelForCausalLM", processor_class="AutoTokenizer", **kw)


def _loaded(arch=None, **spec_kw):
    hf = _LoopModel(SimpleNamespace(n_recurrent_loops=2))
    runtime = RuntimeConfig(device="cpu", apply_chat_template=True, arch=arch or {})
    return HFLocalModel.from_loaded(hf, _LoopTok(), spec=_loop_spec(**spec_kw), runtime=runtime), hf


def test_the_checkpoints_own_count_stands_until_a_run_sets_one():
    model, hf = _loaded()
    assert model.loop_passes() == 2
    model, hf = _loaded(arch={"loop_passes": 4})
    assert model.loop_passes() == 4 and hf.config.n_recurrent_loops == 4
    model.generate("q", max_new_tokens=1)
    assert hf.seen == [4]


def test_at_loop_passes_holds_for_the_block_and_restores_the_count_even_on_an_error():
    model, hf = _loaded(arch={"loop_passes": 3})
    with model.at_loop_passes(1):
        model.generate("q", max_new_tokens=1)
        assert model.loop_passes() == 1
    model.generate("q", max_new_tokens=1)
    assert hf.seen == [1, 3]
    with pytest.raises(RuntimeError, match="boom"):
        with model.at_loop_passes(4):
            raise RuntimeError("boom")
    assert model.loop_passes() == 3
    with pytest.raises(ValueError, match="must be one of"):
        with model.at_loop_passes(9):
            pass
    assert model.loop_passes() == 3


def test_a_nested_config_path_reaches_the_text_config():
    spec = _loop_spec(loop=LoopSpec(passes_attr="text_config.loop_num_passes", choices=(1, 2, 3)))
    hf = _LoopModel(SimpleNamespace(text_config=SimpleNamespace(loop_num_passes=3)))
    model = HFLocalModel.from_loaded(hf, _LoopTok(), spec=spec, runtime=RuntimeConfig(device="cpu"))
    assert model.loop_passes() == 3
    with model.at_loop_passes(1):
        assert hf.config.text_config.loop_num_passes == 1
    assert hf.config.text_config.loop_num_passes == 3


def test_a_wrong_config_path_says_which_spec_field_is_wrong():
    spec = _loop_spec(loop=LoopSpec(passes_attr="text_config.loop_num_passes", choices=(1, 2)))
    model = HFLocalModel.from_loaded(_LoopModel(SimpleNamespace(n_recurrent_loops=2)), _LoopTok(), spec=spec,
                                     runtime=RuntimeConfig(device="cpu"))
    with pytest.raises(AttributeError, match="spec.loop.passes_attr"):
        model.loop_passes()


def test_a_fixed_pass_model_reports_its_count_and_has_no_knob():
    model, _ = _loaded(loop=LoopSpec(passes_attr="n_recurrent_loops", choices=(2,)))
    assert model.loop_passes() == 2 and Capability.LOOP_PASSES not in model.capabilities
    with pytest.raises(CapabilityError):
        with model.at_loop_passes(2):
            pass


def test_a_model_that_is_not_looped_has_no_pass_count():
    model = HFLocalModel.from_loaded(_Model(), _Tok(), spec=ModelSpec(key="t", family="f", model_type="f"),
                                     runtime=RuntimeConfig(device="cpu"))
    assert model.loop_passes() is None and model.loop_choices() == ()
    with pytest.raises(CapabilityError):
        with model.at_loop_passes(2):
            pass


# -- the answer prefix --------------------------------------------------------------------


def test_the_answer_prefix_ends_the_rendered_text_prompt_and_its_stop_token_ends_generation():
    model, hf = _loaded(answer_prefix="<model><text>", answer_stop=("<end>",))
    model.generate("Solve it.", max_new_tokens=1)
    tok = model._hf[1]
    assert tok.last_text == "<bos>[user]Solve it.[/user][assistant]<model><text>" and tok.last_add_special is False
    assert hf.generation_config.eos_token_id == [7, 41]
    # the same prompt for logprobs
    model.logprobs("Solve it.", max_new_tokens=1)
    assert tok.last_text.endswith("[assistant]<model><text>")


def test_the_prefix_is_not_added_to_a_raw_prompt():
    hf = _LoopModel(SimpleNamespace(n_recurrent_loops=2))
    model = HFLocalModel.from_loaded(hf, _LoopTok(), spec=_loop_spec(answer_prefix="<model><text>"),
                                     runtime=RuntimeConfig(device="cpu"))   # completion mode
    model.generate("Solve it.", max_new_tokens=1)
    assert model._hf[1].last_text == "Solve it."


def test_a_stop_token_outside_the_vocabulary_is_an_error_at_load():
    with pytest.raises(ValueError, match="answer_stop tokens"):
        _loaded(answer_prefix="<model><text>", answer_stop=("<nope>",))


def test_stop_tokens_are_read_only_with_a_prefix():
    _, hf = _loaded(answer_stop=("<end>",))
    assert hf.generation_config.eos_token_id == 7


def test_the_multimodal_path_appends_the_prefix_after_the_processor_template():
    spec = ModelSpec(key="fake-vl", family="fake", model_type="fake", hf_repo="fake/vl",
                     auto_class="AutoModelForImageTextToText",
                     vision=VisionSpec(merge_size_attr=None, grid_source="fixed"),
                     answer_prefix="<model><text>")
    proc = _Proc()
    model = HFLocalModel.from_loaded(_MMModel(), proc, spec=spec, runtime=RuntimeConfig(device="cpu"))
    model.generate(Inputs(prompt="What is it?"), max_new_tokens=1)
    assert proc.last_inputs["text"] == ["<bos>[user]What is it?[/user][assistant]<model><text>"]


# -- the last answer message of a turn ------------------------------------------------------

MODEL, THINK, TEXT, END, EOS, PAD = 92, 91, 90, 41, 7, 0


def _last(ids, opened):
    return last_answer_message(ids, MODEL, TEXT, END, opened=opened)


def test_the_opened_message_is_the_answer_when_the_turn_ends_with_it():
    assert _last([5, END, EOS], True) == [5]
    assert _last([5, 6, END, EOS, PAD, PAD], True) == [5, 6]            # a padded row of a batch


def test_a_later_text_message_is_the_answer_and_thinking_between_is_left_out():
    assert _last([5, 6, END, MODEL, TEXT, 8, END, EOS], True) == [8]    # reasoning, then the answer alone
    assert _last([3, END, MODEL, THINK, 9, 9, END, MODEL, TEXT, 30, END, EOS], True) == [30]
    # without the prefix the turn opens with thinking
    assert _last([MODEL, THINK, 9, END, MODEL, TEXT, 5, END, EOS], False) == [5]


def test_a_turn_cut_by_the_output_cap_gives_the_last_text_written_so_far():
    assert _last([3, END, MODEL, THINK, 9], True) == [3]                # cut inside later thinking
    assert _last([3, END, MODEL, TEXT], True) == [3]                    # cut as the next answer opens
    assert _last([3, END, MODEL, TEXT, 4], True) == [4]                 # cut inside the next answer
    assert _last([5, 6], True) == [5, 6]                                # cut inside the opened message
    assert _last([MODEL, THINK, 9], False) == []                        # cut inside the first thinking
    assert _last([MODEL, THINK, 9, END], False) == []                   # no text message at all
    assert _last([], True) == []


def test_a_turn_without_message_tokens_is_returned_whole():
    assert _last([5, 6, EOS], False) == [5, 6, EOS]


class _TurnTok(_LoopTok):
    """The prefix "<model><text>" is two tokens, and the message tokens decode to nothing."""

    vocab = {"<end>": END, "<text>": TEXT, "<model>": MODEL}

    def __call__(self, text, return_tensors="pt", add_special_tokens=True):
        opened = text.endswith("<model><text>")
        enc = super().__call__(text[:-len("<model><text>")] if opened else text, return_tensors, add_special_tokens)
        if opened:
            ids = torch.cat([enc["input_ids"], torch.tensor([[MODEL, TEXT]])], dim=1)
            enc = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        return enc

    def decode(self, ids, skip_special_tokens=False):
        special = {MODEL, THINK, TEXT, END, EOS, PAD} if skip_special_tokens else set()
        return super().decode([i for i in ids if int(i) not in special])


class _TurnModel(_LoopModel):
    """Writes a scripted turn after the prompt."""

    def __init__(self, turn):
        super().__init__(SimpleNamespace(n_recurrent_loops=2))
        self.turn, self.kwargs = turn, {}

    def generate(self, input_ids=None, attention_mask=None, max_new_tokens=64, **kwargs):
        self.kwargs = kwargs
        turn = self.turn[:max_new_tokens]
        stops = kwargs.get("eos_token_id") or []
        cut = next((i + 1 for i, t in enumerate(turn) if t in stops), len(turn))
        seq = torch.cat([input_ids, torch.tensor([turn[:cut]])], dim=1)
        if kwargs.get("return_dict_in_generate"):
            return SimpleNamespace(sequences=seq, scores=[torch.zeros(1, 100) for _ in range(cut)])
        return seq


def _turn_model(turn, prefix="<model><text>", **spec_kw):
    hf = _TurnModel(turn)
    spec = _loop_spec(answer_prefix=prefix, **spec_kw,
                      turn=TurnSpec(message_open="<model>", answer_open="<text>", message_end="<end>"))
    return HFLocalModel.from_loaded(hf, _TurnTok(), spec=spec,
                                    runtime=RuntimeConfig(device="cpu", apply_chat_template=True)), hf


def test_generate_returns_the_last_text_message_of_the_turn():
    # the opened message holds reasoning ("34"), a thinking message follows, then the answer ("6")
    model, hf = _turn_model([5, 6, END, MODEL, THINK, 9, END, MODEL, TEXT, 8, END, EOS])
    assert model.generate("Solve it.") == "6"
    assert "eos_token_id" not in hf.kwargs                  # the turn runs to the checkpoint's own end
    assert hf.generation_config.eos_token_id == 7
    # a one-step answer: the opened message is the turn
    model, _ = _turn_model([5, END, EOS])
    assert model.generate("Solve it.") == "3"
    # without the prefix the model opens with thinking; the answer is still the last text message
    model, _ = _turn_model([MODEL, THINK, 9, END, MODEL, TEXT, 8, END, EOS], prefix="")
    assert model.generate("Solve it.") == "6"


def test_logprobs_reads_the_opened_message_only():
    model, hf = _turn_model([5, 6, END, MODEL, TEXT, 8, END, EOS])
    tokens = model.logprobs("Solve it.", max_new_tokens=16)
    assert hf.kwargs["eos_token_id"] == [7, END]
    assert len(tokens) == 3                                  # "3", "4" and the token that closes the message


def test_a_turn_token_outside_the_vocabulary_is_an_error_at_load():
    with pytest.raises(ValueError, match=r"spec.turn tokens \['<nope>'\]"):
        HFLocalModel.from_loaded(_TurnModel([]), _TurnTok(), runtime=RuntimeConfig(device="cpu"),
                                 spec=_loop_spec(turn=TurnSpec(message_open="<model>", answer_open="<nope>",
                                                               message_end="<end>")))


# -- the real class at toy size -----------------------------------------------------------


def _tiny_dory():
    if not hasattr(transformers, "DoryForCausalLM"):
        pytest.skip(f"transformers {transformers.__version__} has no Dory class (needs >= 5.24)")
    cfg = transformers.DoryConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=6, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=64, n_input_layers=2, n_output_layers=2,
        n_recurrent_loops=2, sliding_window=8, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    torch.manual_seed(0)
    return transformers.DoryForCausalLM(cfg).eval()


def test_on_the_real_dory_class_the_count_decides_how_many_times_the_block_runs():
    """6 modules = 2 input + 2 recurrent + 2 output: a forward runs 4 + 2n layers at n loops,
    and returns as many attention maps. The knob is the one the registered spec names."""
    hf = _tiny_dory()
    hf.config._attn_implementation = "eager"
    spec = get_spec("dory1.0-4b")
    assert hf.config.n_recurrent_layers == 2 and hasattr(hf.config, spec.loop.passes_attr)
    model = HFLocalModel.from_loaded(hf, _LoopTok(), spec=spec,
                                     runtime=RuntimeConfig(device="cpu", arch={"loop_passes": 3}))
    ids = torch.randint(3, 128, (1, 12))

    def executions():
        with torch.no_grad():
            return len(hf(input_ids=ids, output_attentions=True, use_cache=False).attentions)

    assert model.loop_passes() == 3 and executions() == 10
    # the backend leaves the spec's loop layout on the module, and a trace says which layer
    # execution each of its hidden states and attention maps belongs to
    trace = model.forward("abc", capture={Capability.HIDDEN_STATES, Capability.ATTENTION})
    plan = trace.extras["execution"]
    assert (plan["n_layers"], plan["n_steps"], plan["loop_start"], plan["loop_end"], plan["passes"]) == (6, 10, 2, 4, 3)
    assert [layer for layer, _ in plan["steps"]] == [0, 1, 2, 3, 2, 3, 2, 3, 4, 5]
    assert len(trace.attentions) == 10 and len(trace.hidden_states) == 11
    with model.at_loop_passes(1):
        assert executions() == 6
        assert model.forward("abc", capture={Capability.LOGITS}).extras["execution"]["n_steps"] == 6
        one = hf(input_ids=ids).logits
    with model.at_loop_passes(4):
        assert executions() == 12
        assert not torch.allclose(one, hf(input_ids=ids).logits)
    assert executions() == 10


@pytest.mark.parametrize("key", ["tml-d24-varloop", "inkling-2-mini"])
def test_the_inkling_image_grid_is_already_in_tokens(key):
    """The Inkling 2 processor reports the grid of image tokens, while the vision config still
    carries spatial_merge_size = 2. Dividing by it gave 6 x 6 maps over 144 image tokens."""
    from types import SimpleNamespace

    import torch

    from evalrx.core.tokentype import build_token_type_map
    from evalrx.models.backends.hf._util import _populate_vision_extras

    vision = get_spec(key).vision
    config = SimpleNamespace(image_token_id=7, vision_config=SimpleNamespace(spatial_merge_size=2))
    ids = torch.tensor([1, 2] + [7] * 144 + [3])
    enc = {"image_grid_thw": torch.tensor([[1, 12, 12]])}
    extras: dict = {}
    _populate_vision_extras(extras, ids, enc, config, vision)
    assert extras["image_spatial_shape"] == (12, 12) and int(extras["image_token_mask"].sum()) == 144
    ttm = build_token_type_map(ids, enc, config, vision)
    assert ttm.grids == [(1, 12, 12)] and len(ttm.patches) == len(ttm.image_pos) == 144
    assert ttm.patches[-1] == (0, 0, 11, 11)
