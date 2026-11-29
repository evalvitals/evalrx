<div align="center">

# EvalRX

### See why your model fails — and verify what fixes it.

[![Demo report](https://img.shields.io/badge/Demo_report-live-39A96B?style=for-the-badge)](https://evalvitals.github.io/evalrx/demo/)
[![PyPI package](https://img.shields.io/pypi/v/evalrx?label=PyPI%20package&color=3D8DFF&style=for-the-badge)](https://pypi.org/project/evalrx/)

[![Paper](https://img.shields.io/badge/arXiv-paper-b31b1b.svg)](https://arxiv.org/pdf/2610.25767)
[![Python versions](https://img.shields.io/pypi/pyversions/evalrx?color=3D8DFF)](https://pypi.org/project/evalrx/)
[![Docs](https://img.shields.io/badge/docs-live-3D8DFF)](https://evalvitals.github.io/evalrx/overview/)
[![CI](https://github.com/evalvitals/evalrx/actions/workflows/ci.yml/badge.svg)](https://github.com/evalvitals/evalrx/actions/workflows/ci.yml)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-39A96B)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/model-health-teaser-dark.svg">
  <img src="docs/assets/figures/model-health-teaser.svg" alt="A model-health signal enters a loop that probes, explains, verifies, and repairs the model." width="720">
</picture>

[Quickstart](docs/getting_started.md) · [Examples](examples/README.md) · [GitHub](https://github.com/evalvitals/evalrx)

</div>

EvalRX turns case-level evaluation results into verified failure diagnoses. It finds candidate patterns, tests hypotheses on held-out data, and can validate repairs against the unchanged model.

## See a real run

<div align="center">

[![A real EvalRX run: probing through repair on Gemma-4-E2B and MMAU](https://raw.githubusercontent.com/evalvitals/evalvitals-pages/main/docs/assets/videos/evalrx-final.gif)](https://evalvitals.github.io/evalrx/demo/)

**256 cases → 162 failures → 25 repaired, 0 broken.**<br>
A real 20-minute run, replayed in 81 seconds.

[Browse the reports](https://evalvitals.github.io/evalrx/demo/) · [Watch the full video](https://github.com/evalvitals/evalvitals-pages/blob/main/docs/assets/videos/final.mp4)

</div>

## Run the demo

You need Python 3.11+ and an installed, authenticated coding-agent CLI. No subject model, model weights, or GPU are needed.

```bash
pip install evalrx
evalrx demo --backend codex --serve-report
```

Replace `codex` with `claude_code`, `opencode`, `gemini_cli`, `kimi_cli`, or `antigravity` if needed. The CLI provider may charge for model usage.

The demo analyzes 120 real VLM evaluation rows, reserves 40% for held-out confirmation, and writes `evalrx_demo_output/report.html`. [How to read the report →](docs/getting_started.md#read-the-result)

## Use your own results

Provide JSON or JSONL with one flat record per evaluated case. Include an outcome and any signals you want to investigate; field names are flexible.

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

Use `--group-col` when several rows come from the same underlying item; omit it when rows are independent. Add `-q "Your analysis question"` to focus the investigation. [Input guide →](docs/getting_started.md#use-your-own-results)

## What you get

- **Candidate failure patterns** found by agent-written analysis code.
- **Falsifiable hypotheses**, not just narrative explanations.
- **Held-out verdicts** from rows the analysis never used.
- **An auditable report** with records, figures, tables, and the code that ran.

A proposed hypothesis is not automatically a verified finding. An inconclusive result is valid and preferable to an unsupported repair.

## How the full loop works

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/loop-diagram-dark.svg">
  <img src="docs/assets/figures/loop-diagram.svg" alt="Probe, Explore, and Diagnose feed held-out Verify. Supported mechanisms reach Repair; only fixes that beat the baseline are accepted." width="900">
</picture>
</div>

**Probe → Explore → Verify → Repair → Re-test.** A rejected hypothesis returns to probing. A repair is accepted only when it beats the unchanged baseline on held-out cases; you control the maximum repair level.

[Full-loop guide](docs/quickstart.md#diagnosis-loop) · [Intervention guide](docs/intervention.md)

## Go further

- [Analyzer library](docs/analyzers.md) and [Python API examples](docs/quickstart.md#bring-your-own-model)
- [Benchmark models and datasets](examples/benchmark/README.md)
- [CLI reference](docs/cli.md) and [installation extras](pyproject.toml)
- [More examples](examples/README.md) and [roadmap](docs/roadmap.md)

## Project status

EvalRX is an early-stage research toolkit. Interfaces may change, and some advanced examples require model weights, a GPU, or an external coding-agent CLI. Bug reports, reproducible failure cases, and contributions are welcome.

## License

[PolyForm Noncommercial License 1.0.0](LICENSE). Third-party components remain subject to their respective licenses.
