# EvalRX

EvalRX helps you find why a model fails, test the explanation on held-out data, and repair the model. It is designed for open-weight models and also supports API-based evaluation.

[Documentation](https://evalvitals.github.io/evalrx/overview/) · [Demo](https://evalvitals.github.io/evalrx/demo/) · [Examples](examples/README.md) · [Paper](https://arxiv.org/pdf/2610.25767)

## How it works

EvalRX runs an agent-led loop:

1. **Probe** evaluation results and collect failing cases.
2. **Explore** the data and form hypotheses about the failures.
3. **Verify** each hypothesis on a held-out split that exploration never used.
4. **Repair** the prompt, inference process, model internals, or weights.
5. **Re-test** every fix against the unchanged baseline.

Only a fix that wins on held-out cases is accepted. A run may also end inconclusive. You choose the question and the maximum repair level; the loop runs unattended between them.

[Full-loop quickstart](docs/quickstart.md#diagnosis-loop) · [Intervention guide](docs/intervention.md)

## Quickstart

Install EvalRX:

```bash
pip install evalrx
```

Analyze a file or directory of JSON/JSONL evaluation results:

```bash
evalrx explore ./results \
  --backend codex \
  -q "What distinguishes failed cases from successful ones?" \
  --serve-report
```

Replace `codex` with `claude_code`, `opencode`, `gemini_cli`, `kimi_cli`, or `antigravity` if needed. The selected coding-agent CLI must be installed and authenticated separately.

To re-test findings on unseen rows, add `--holdout-frac 0.4 --holdout-confirm`. Use `--group-col` when multiple rows come from the same item. See [held-out confirmation](https://evalvitals.github.io/evalrx/holdout_confirmation/).

Open an existing report or export a standalone HTML file:

```bash
evalrx serve evalrx_explore_output
evalrx report evalrx_explore_output --out report.html
```

Each run writes an auditable output bundle:

```text
evalrx_explore_output/
├── exploratory_report.json   # observations, signals, and hypotheses
├── records.json              # normalized records used by the analysis
├── figures/                  # generated charts
├── tables/                   # analysis-ready tables
└── analysis.py               # generated code that was executed
```

See the [CLI reference](docs/cli.md) for all commands.

## Installation options

The core package does not require Torch. Install extras only when needed:

```bash
pip install "evalrx[api]"         # OpenAI-compatible and API models
pip install "evalrx[local]"       # local Hugging Face models and Torch
pip install "evalrx[jax]"         # JAX adapter
pip install "evalrx[finetune]"    # LoRA fine-tuning with peft
pip install "evalrx[viz,stats]"   # plots and inferential statistics
```

The full extras list is in [`pyproject.toml`](pyproject.toml). For development:

```bash
pip install -e ".[dev]"
pytest -m "not gpu"
```

Colab examples are in [examples/colab](examples/colab/README.md).

## Supported models

Built-in benchmark configurations cover:

- Qwen 3.5 and Qwen 3 Omni
- Gemma 4
- Nemotron 3 Nano and Nemotron 3 Nano Omni
- Gemini 2.5 and 3.x

Open-weight models can use an OpenAI-compatible endpoint (`--backend endpoint`) or run locally (`--backend hf_local`). Gemini uses `--backend gemini` with `GEMINI_API_KEY`.

See [examples/benchmark](examples/benchmark/README.md) for model keys, modalities, datasets, hardware requirements, and run commands.

## Repair levels

Repairs are ordered by how deeply they change the system. The default ceiling is **L2**; EvalRX does not raise it automatically.

| Level | Repair |
|---|---|
| L1 | Prompt and instruction rewrites |
| L2 | Multi-call inference, tools, and aggregation around an unchanged model |
| L3a | Read model internals, such as attention-guided cropping or contrastive decoding |
| L3b | Modify model internals, such as attention reweighting or activation steering |
| L4 | Fine-tuning or weight-space edits |

L3b and L4 require open weights. API backends support repairs up to L2. See [Intervention & Verification](docs/intervention.md) and [Weight Edits & Probe Tools](docs/wsp_and_probe_tools.md) for details and limitations.

## Use as a library

Analyzers share the same interface:

```python
from evalrx import Capability, compose
from evalrx.analyzers.attention.summary import AttentionAnalyzer

model = compose("qwen2.5-7b-instruct", "hf_local", want={Capability.ATTENTION})
result = AttentionAnalyzer(layer=-1, top_k=5).run(model, "The Eiffel Tower is in")
print(result.summary())
```

Analyzers can also run as agent tools. `ProbeToolbox` describes available probes, checks their inputs, and explains when a probe cannot run. See the [analyzer guide](docs/analyzers.md), [architecture guide](docs/architecture.md), and [probe tools guide](docs/wsp_and_probe_tools.md#probe-tools).

## Project status

EvalRX is an early-stage research toolkit. Interfaces may change, and some examples require model weights, a GPU, or an external coding-agent CLI.

Bug reports, reproducible failure cases, analyzer contributions, and evaluation integrations are welcome. Development plans are in the [roadmap](docs/roadmap.md).

## License

[PolyForm Noncommercial License 1.0.0](LICENSE). Noncommercial use is permitted under its terms. Third-party components remain subject to their respective licenses.
