# EvalRX

**Turn evaluation logs into verified failure diagnoses.**

EvalRX is for researchers and evaluation engineers who have case-level results and want to know why a model fails. It explores candidate patterns, proposes falsifiable hypotheses, and re-tests them on held-out rows. Optional repair workflows test fixes against the unchanged model.

[Quickstart](docs/getting_started.md) · [Documentation](https://evalvitals.github.io/evalrx/overview/) · [Demo report](https://evalvitals.github.io/evalrx/demo/) · [Paper](https://arxiv.org/pdf/2610.25767)

## Run the demo

You need Python 3.11+ and an installed, authenticated coding-agent CLI. The demo needs no subject model, model weights, or GPU.

```bash
pip install evalrx
evalrx demo --backend codex --serve-report
```

Replace `codex` with `claude_code`, `opencode`, `gemini_cli`, `kimi_cli`, or `antigravity` if needed. The CLI provider may charge for its model usage.

The demo analyzes 120 real VLM evaluation rows, reserves 40% for held-out confirmation, and writes `evalrx_demo_output/report.html`. See [what the demo contains and how to read it](docs/getting_started.md#read-the-result).

## Use your own results

Provide a JSON/JSONL file or directory with one flat record per evaluated case. Field names are flexible; include an outcome and any case-level signals you want to investigate.

```jsonl
{"case_id":"case-001","item_id":"item-001","prediction":"yes","expected":"no","outcome":"FAIL","category":"negation"}
{"case_id":"case-002","item_id":"item-002","prediction":"42","expected":"42","outcome":"PASS","category":"arithmetic"}
```

```bash
evalrx explore ./results.jsonl \
  --backend codex \
  --outcome-col outcome \
  --group-col item_id \
  --holdout-frac 0.4 \
  --holdout-confirm \
  --serve-report
```

Use `--group-col` when several rows come from the same underlying item; omit it when rows are independent. Add `-q "Your analysis question"` to focus the investigation. See the [input guide](docs/getting_started.md#use-your-own-results).

## What you get

- **Observations and candidate signals** found by agent-written analysis code.
- **Hypotheses** that can be falsified, not just narrative explanations.
- **Held-out verdicts** from rows the exploration never used.
- **An auditable report** with records, figures, tables, and the code that ran.

A proposed hypothesis is not automatically a verified finding. An inconclusive result is valid and preferable to an unsupported repair.

## Go further

- [Full diagnosis and repair loop](docs/quickstart.md#diagnosis-loop): probe a model, verify a mechanism, and test repairs.
- [Intervention guide](docs/intervention.md): prompt, inference, internals, and weight-space repairs.
- [Analyzer library](docs/analyzers.md) and [Python API examples](docs/quickstart.md#bring-your-own-model).
- [Benchmark models and datasets](examples/benchmark/README.md).
- [CLI reference](docs/cli.md) and [installation extras](pyproject.toml).

## Project status

EvalRX is an early-stage research toolkit. Interfaces may change, and some advanced examples require model weights, a GPU, or an external coding-agent CLI.

Bug reports, reproducible failure cases, analyzer contributions, and evaluation integrations are welcome. See the [roadmap](docs/roadmap.md).

## License

[PolyForm Noncommercial License 1.0.0](LICENSE). Third-party components remain subject to their respective licenses.
