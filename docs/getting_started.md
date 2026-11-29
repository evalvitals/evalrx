# Quickstart

Use this path if you already have case-level evaluation results. EvalRX will
explore candidate failure patterns, propose hypotheses, and test them on rows
reserved before exploration. Model repair is a separate, optional next step.

## Before you start

- Python **3.11 or newer**.
- One installed and authenticated coding-agent CLI: `codex`,
  `claude_code`, `opencode`, `gemini_cli`, `kimi_cli`, or
  `antigravity`. Use `--coder-binary` if its executable is not on `PATH`.
- No subject model, model weights, or GPU are needed for the packaged demo.

The coding agent processes the sample or your evaluation data through its own
provider. Check that provider's data and usage-cost policies before running.

## Run the packaged demo

```bash
pip install evalrx
evalrx demo --backend codex --serve-report
```

The demo includes 120 real VLM yes/no evaluation rows across three checkpoints.
It supplies the analysis question, names the `outcome` column, keeps rows from
the same `image_id` in one split, reserves 40% for held-out confirmation, and
uses the same backend to grade hypotheses. No image files or model inference
are needed.

The sample is outcome-balanced for teaching and must not be used to reproduce
benchmark claims. Agent-written analysis can vary between runs; an unsupported
or inconclusive hypothesis is a valid outcome.

Reports are always written to `evalrx_demo_output/`. `--serve-report` opens
the static `report.html` in a browser; it does not require the `ui` extra.
Use `--out` to choose another directory:

```bash
evalrx demo --backend claude_code --out my_demo --serve-report
```

## Read the result

Open `evalrx_demo_output/report.html` and start with these sections:

1. **Observations**: patterns in the exploration rows.
2. **Candidate signals**: measured associations and host-checked statistics.
3. **Hypotheses**: proposed mechanisms, not automatically validated findings.
4. **Held-out Verdicts**: frozen tests re-run on rows exploration never saw.

Pay particular attention to `probe_type` and `checkpoint`: a pattern may
reflect how the evaluation was constructed rather than a causal model property.
Associations alone do not establish causation.

The output directory also contains:

```text
evalrx_demo_output/
├── report.html               # portable report
├── exploratory_report.json   # observations, candidate signals, hypotheses
├── confirm_report.json       # held-out verdicts
├── records.json              # normalized exploration records
├── holdout_records.json      # rows excluded from exploration
├── analysis.py               # generated code that actually ran
├── figures/
└── tables/
```

## Use your own results

Use a JSON/JSONL file or a directory containing them. A flat list of JSON
objects and one JSON object per JSONL line both work. Field names are flexible;
include an outcome column and any case-level signals that may explain it.
This is an example, not a required schema:

```jsonl
{"case_id":"case-001","item_id":"item-001","prediction":"yes","expected":"no","outcome":"FAIL","category":"negation"}
{"case_id":"case-002","item_id":"item-002","prediction":"42","expected":"42","outcome":"PASS","category":"arithmetic"}
```

Then run:

```bash
evalrx explore ./results.jsonl \
  --backend codex \
  --outcome-col outcome \
  --group-col item_id \
  --holdout-frac 0.4 \
  --holdout-confirm \
  --serve-report
```

- `--outcome-col` explicitly selects the target instead of relying on name
  detection.
- `--group-col` keeps all rows from one underlying item on the same side of
  the split. Omit it when each row is independent.
- `--holdout-frac 0.4 --holdout-confirm` reserves data before exploration and
  re-tests frozen recipes and hypotheses afterward. Use enough rows for both
  outcomes to be represented.
- Add `-q "Which failure patterns matter, and why?"` to ask a specific
  question. Without it, EvalRX uses a general exploration question.

See [Held-out Confirmation](holdout_confirmation.md) for split design,
limitations, and agent-trajectory caveats. For arbitrary result folders,
continuous outcomes, and Python calls, see [Exploratory Analysis](m2_analysis.md).

## Choose the next workflow

- **I want to repair a model:** follow the [full diagnosis loop](quickstart.md#diagnosis-loop),
  then read [Intervention & Verification](intervention.md). Deeper repair
  levels require open weights and may require a GPU.
- **I have an evaluation codebase but no result logs:** use
  [Run a Codebase, Then Explore](quickstart.md#run-a-codebase-then-explore).
- **I want direct analyzer APIs:** see [Workflows and API Examples](quickstart.md)
  and the [Analyzer Zoo](analyzers.md).
- **I need every CLI option:** see the [CLI reference](cli.md).

For local Hugging Face models, install `pip install "evalrx[local]"`. The
[complete extras list](https://github.com/evalvitals/evalrx/blob/main/pyproject.toml) covers API, JAX, fine-tuning,
visualization, statistics, and development dependencies.
