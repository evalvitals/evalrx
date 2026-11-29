# Command-Line Interface

Installing the package installs one console script, `evalrx`
(`evalrx.cli:main`), with nine subcommands. `evalrx <command> --help` is
always the source of truth for flags; this page is the map of which command
does what and how they chain together.

```bash
evalrx --help
evalrx <command> --help
```

`-v` / `--verbose` (before the subcommand) turns on EvalRX's internal
stage-by-stage narration for any of them. Any command that prints a local UI
address or a just-written report file (`serve`, `dashboard`, and the
`report.html` every `explore` run writes) prints it as a clickable link in a
terminal that supports OSC 8 hyperlinks (most modern ones do); it degrades
to plain text automatically on a redirected/non-tty stream, or set
`EVALRX_NO_HYPERLINKS=1` to force plain text.

## `evalrx run`

Evaluate a registered model on a dataset, then run the existing M1 probing,
M2 analysis, M3 diagnosis, M4 verification and M5 repair workflow. This is the
packaged benchmark runner; it works from an installed wheel as well as a checkout.
`--baseline-only` stops after evaluation and requires no judge.

```bash
evalrx run --modality llm --model gemma-4-e2b --dataset bbh_word_sorting \
  --backend jax_local --device tpu --limit 128 --download-limit 128 \
  --judge-provider agy --judge-model gemini-3.8-flash-low \
  --max-new-tokens 512 --temperature 0 --analyzer-max-cases 8 \
  --fix-tier L2 --fix-repair-rounds 2 \
  --allow-codegen --explore --m2-codegen --skip-surgery
```

The [Colab notebooks](https://github.com/evalvitals/evalrx/tree/ruinan/examples/colab)
include agent installation, authentication and actual execution cells.
For agy API-key authentication, set `modelProvider` to `gemini` in
`~/.gemini/antigravity-cli/settings.json` and supply `GEMINI_API_KEY` through
the environment. EvalRX launches agy for judgments and coding-agent stages.
`--skip-surgery` omits separate surgery experiments but **does not** skip M5
repair search; `--skip-m5` is its legacy alias.

Other supported judge providers are `claude`, `codex`, and the `gemini` API.
The API-only judge requires a separate coding-agent override such as
`--coder-provider gemini_cli` when code generation is enabled. Without one,
use `--no-allow-codegen --no-explore --no-m2-codegen --skip-surgery`.

Use `evalrx run --help` for all controls, `--list` for model support, and
`--download-only` to prepare data. EXPLORE selects a candidate; CONFIRM tests it
once. `--run-dir` and `--data-dir` control runtime files. The text-LLM slice
definitions ship with the package (their rows are fetched from the HF
datasets-server at download time, which needs the `data` extra); ChartQA is
bundled with the package.

`explore` and `run-codebase` retain their narrower result-analysis workflows
(M2/M3 and optional held-out confirmation); they do not run the full M1–M5 loop.

## The two jobs a subcommand does

| Job | Commands |
|---|---|
| **Produce** a run — evaluate a model or analyze results/code | [`run`](#evalrx-run), [`demo`](#evalrx-demo), [`explore`](#evalrx-explore), [`run-codebase`](#evalrx-run-codebase) |
| **View or export** a finished run — everything below reads a run directory, none of them re-run the model | [`serve`](#evalrx-serve), [`report`](#evalrx-report), [`publish-report`](#evalrx-publish-report), [`dashboard`](#evalrx-dashboard-deprecated), [`export-langfuse`](#evalrx-export-langfuse), [`backfill-langfuse`](#evalrx-backfill-langfuse) |

A "run directory" is either an `explore` output (`exploratory_report.json` +
`figures/` + `tables/`) or a loop run (`run.json`/`M1..M5`, or a `logs/`
folder holding those) — every viewing command accepts either shape.

## Which viewer command do I want?

Four commands all read the same run directory and this is the part that
actually confuses people, because two of them sound like the same thing:

| Command | What it produces | When to reach for it |
|---|---|---|
| `evalrx serve` | Starts a local FastAPI server and opens the **dynamic** React report UI (`http://127.0.0.1:8501` by default) — the same interactive interface used throughout this repo's own examples. Nothing is written to disk beyond a small `.evalrx-cache` unless you also ask it to publish. | Default choice. Point it at a run dir, or launch with none and drop a `.zip` on the page. `--runs-root` adds a runs panel to browse several experiments from one server. |
| `evalrx report` | Renders the **same** React UI but bakes it into one portable, self-contained `report.html` — no server, no network. | Sharing a result with someone who won't run a Python server, or archiving a run as a single file. |
| `evalrx publish-report` | Compiles and caches the underlying `ReportData` + layout spec that both `serve` and `report` render, without launching or exporting anything. | Pre-warming the cache for a run before serving it, or CI. |

`serve`/`report`/`publish-report` all take `--source {auto,local,langfuse}` +
`--trace-id`: point them at a Langfuse trace instead of a local directory.

## `evalrx demo`

Run the default evaluation-log workflow on a packaged sample of 120 real VLM
evaluation rows. The command supplies the question, outcome and group columns,
a 40% held-out split, and held-out confirmation. No subject model, images, model
weights, or GPU are required. The selected coding-agent CLI must be installed
and authenticated separately and may incur provider charges.

```bash
evalrx demo --backend codex --serve-report
```

The output defaults to `evalrx_demo_output/`, including a portable
`report.html` and `confirm_report.json`. The sample is outcome-balanced for
teaching, not a reproduction of benchmark results. See the
[Quickstart](getting_started.md) for a guided reading of the report.

| Flag | Default | Purpose |
|---|---|---|
| `--backend` (`--coder-provider`) | `codex` | Coding-agent CLI; the same choices as `explore`. |
| `--model` (`--coder-model`) | backend default | Model name passed to the coding agent. |
| `--coder-binary` | auto-detect | Explicit path to the CLI executable. |
| `--out` | `evalrx_demo_output` | Output directory. |
| `--timeout-sec` / `--max-attempts` | `900` / `2` | Per-attempt timeout and repair-retry budget. |
| `--serve-report` | off | Open the generated static HTML report. |
| `--no-narrate` | off | Disable live terminal narration. |

## `evalrx explore`

Single-shot exploratory analysis (M2 + M3) over a results directory — no
loop, no code. A local CLI coding agent writes and runs the analysis code;
the host adjudicates the statistics and renders figures.

```bash
evalrx explore ./results \
  --backend codex \
  -q "What distinguishes failed cases from successful ones?" \
  --serve-report
```

By default this prints one live, aligned line per stage as it actually
happens — the same `M2  explore ············ …` style the landing page's
"simulated run" walkthrough shows, except every count and duration here is
real (figures rendered, candidate signals found, hypotheses proposed, a
repair-retry when the coding agent's first attempt needs fixing). Pass
`--no-narrate` for plain output (e.g. when piping to a file); color is
already skipped automatically for a non-tty stream or when `NO_COLOR` is
set.

| Flag | Default | Purpose |
|---|---|---|
| `path` (positional) | — | File or directory of JSON/JSONL results. Required. |
| `-q, --question` | *"Explore this dataset…"* | Natural-language analysis question for the coding agent. |
| `--outcome-col` | auto-detect | Target/outcome column name. Falls back to unsupervised EDA when none is found. |
| `--out` | `evalrx_explore_output` | Output directory for report/code/figures/tables. |
| `--backend` (`--coder-provider`) | `antigravity` | Coding-agent CLI: `antigravity`, `codex`, `claude_code`, `opencode`, `gemini_cli`, `kimi_cli`. Must be installed + authenticated separately. |
| `--model` (`--coder-model`) | backend default | Model name passed to the coding agent. |
| `--group-col` | — | Column naming the unit rows were cut from. Keeps each group on one side of the held-out split and resamples whole groups for held-out intervals. See [Held-out Confirmation](holdout_confirmation.md). |
| `--time-col` | by name | Time column, when its name does not say so. |
| `--text-col` | — | Free-text column to mine for keyword recipes (chosen on the exploration half, re-tested on the held-out half). Needs `--holdout-frac`. |
| `--data-card FILE` | — | JSON/YAML answering `unit`, `extraction`, `threshold`, `aggregation`; printed in the report's caveats. Also `--row-unit`, `--row-extraction`, `--outcome-threshold`, `--deployment-aggregation`. |
| `--max-rows` / `--max-files` | `2000` / `200` | Caps on what the host loads. Rows dropped by `--max-rows` are reported with a warning. |
| `--timeout-sec` / `--max-attempts` | `120` / `2` | Per-attempt timeout and repair-retry budget. |
| `--serve-report` | off | Open the run's `report.html` in a browser when it finishes. |
| `--skill DIR` (repeatable) | — | Agent-Skill directory to style agent-authored figures. Implies `--allow-skills`. |
| `--no-skills` | off | Skip the package's bundled skills (e.g. `nature-figure`). |
| `--no-hypotheses` | off | Skip M3 — stop after M2's takeaways. |
| `--holdout-frac` | `0.0` | Fraction held out *before* exploration (outcome-stratified, deterministic). |
| `--holdout-confirm` | off | Re-test frozen recipes/hypotheses on the held-out rows (`confirm_report.json`). Requires `--holdout-frac > 0`. |
| `--judge-backend` | `same` | Backend of the judge grading each hypothesis against the held-out table (only with `--holdout-confirm`). `same` follows `--backend`; a judge that is also the proposer is flagged in the report. |
| `--judge-model` | per backend | That judge's model: `claude-opus-4-8` on a Claude backend, otherwise `--model`, otherwise the backend's default. |
| `--keep-sandbox` | off | Keep the temporary working directory (a copy of the data) instead of deleting it once artifacts are in `--out`. |
| `--no-narrate` | off | Don't print live per-stage terminal narration (see above). |
| `--progress-path PATH` | — | Also append durable JSONL progress events to `PATH`, for a separate workbench UI — independent of narration; both can run together. |

An explore output renders in the same report as a full run, with M2 and M3
filled in and the other stages marked not run: `--out` gets a portable
`report.html` that opens from disk, and `evalrx serve <out>` shows it live.
A source checkout writes that file only once the renderer is built
(`npm run build` in `evalrx/reporting/web`); an installed package carries it.

## `evalrx run-codebase`

For when you don't have result logs yet — only an evaluation/inference
codebase. A CLI coding agent runs it inside an isolated copy (your original
directory is never modified), harvests a `records.json`/`.jsonl` output, and
hands it to the same `explore` (M2+M3) pipeline.

```bash
evalrx run-codebase ./my_eval_repo \
  --backend claude_code \
  -q "Where does the model fail and why?" \
  --out evalrx_run_codebase_output
```

| Flag | Default | Purpose |
|---|---|---|
| `path` (positional) | — | Directory containing the codebase to run. Required. |
| `-q, --question` | *"Explore this dataset…"* | Also given to the run agent as task context. |
| `--out` | `evalrx_run_codebase_output` | Output directory for workspace/records/report/figures/tables. |
| `--backend` (`--coder-provider`) | `claude_code` | Same choices as `explore`. Used both to run the codebase and to explore it. |
| `--records-name` | `records.json` | Output-contract filename the run agent must write. |
| `--timeout-sec` / `--max-attempts` | `1200` / `2` | Budget for running the codebase itself. |
| `--no-explore` | off | Only run + harvest; skip the M2/M3 explore step. |
| `--serve-report` | off | Same as `explore`. |
| `--no-narrate` | off | Don't print live terminal narration (a `RUN codebase` line plus the `explore` narration above). |

## `evalrx serve`

```bash
evalrx serve outputs/qwen3.5-2b/chartqa
evalrx serve                          # start empty, drop a .zip on the page
evalrx serve --runs-root outputs/     # runs panel over every run under outputs/
```

| Flag | Default | Purpose |
|---|---|---|
| `run_dir` (positional, optional) | none | Run directory. Omit to start with an empty drop-zone. |
| `--port` | `8501` | Loopback port. |
| `--no-browser` | off | Don't auto-open a browser (the default in a headless/remote session). |
| `--source` | `auto` | `auto` \| `local` \| `langfuse`. `auto` uses Langfuse only when `--trace-id` is set. |
| `--trace-id` | — | Langfuse trace id (required with `--source langfuse`). |
| `--runs-root` | `run_dir`'s parent | Where the in-page runs panel looks for other experiments. |

A run still being written is followed live: the top bar reads "run in
progress", and the page swaps in the new report each time the run logs
something, on whatever view is open, until the run logs its end (`run_end`).
A run that stops logging without ending reads as unfinished, with how long it
has been quiet. Such a run is compiled in memory and published into its
directory only once it ends.

**Compare** in the top bar puts the run on screen beside another the runs
panel lists (`#/compare/<id>`): their metrics and stage outcomes in one table,
and the cases both evaluated that passed in one run and failed in the other,
each a link into the case studio. Runs are joined by case id, and the page
says when they used different datasets or one is an explore output. A portable
`report.html` holds a single run, so it has no Compare.

## `evalrx report`

Exports the same UI `serve` shows, as one portable HTML file — no server
needed to view it afterward.

```bash
evalrx report outputs/qwen3.5-2b/chartqa --out chartqa_report.html
```

| Flag | Default | Purpose |
|---|---|---|
| `run_dir` (positional) | `outputs` | Run directory holding `run.json`/`M1..M5`, or a `logs/` folder. |
| `--out, -o` | `<run_dir>/report.html` | Output HTML path. |
| `--embed-media` | `representative` | `representative` \| `all` \| `none` — how much image/audio to inline. |
| `--audio-bitrate` | `48k` | Transcodes inlined lossless audio to mono MP3 via `ffmpeg` (needs `ffmpeg` on `PATH`); `none` inlines the original bytes. |
| `--no-audio` | off | Skip audio transcoding entirely (forces `--embed-media none`). |
| `--source` / `--trace-id` | `local` / — | Same Langfuse switch as `serve`. |

## `evalrx publish-report`

Compiles and caches `ReportData` plus the validated json-render layout that
`serve`/`report` both render — without launching a server or writing an
HTML file. Useful for pre-warming a run's cache, or in CI.

```bash
evalrx publish-report outputs/qwen3.5-2b/chartqa
```

Takes `run_dir` (positional, default `outputs`), `--source`, `--trace-id` —
same meanings as `report`.

## `evalrx export-langfuse`

Maps a finished run (M1–M4, fixes, scores) onto Langfuse Traces, Spans, and
Scores — either as a static JSON bundle or a live sync.

```bash
evalrx export-langfuse outputs/qwen3.5-2b/chartqa --out trace.json
evalrx export-langfuse outputs/qwen3.5-2b/chartqa --sync   # push to a live Langfuse server
```

| Flag | Default | Purpose |
|---|---|---|
| `run_dir` (positional) | `outputs` | Run directory. |
| `--out, -o` | `<run_dir>/langfuse_trace.json` | Output JSON path (ignored with `--sync`). |
| `--sync` | off | Push directly to a live Langfuse server instead of writing a file. |

## `evalrx backfill-langfuse`

Queues an already-completed run for reliable Langfuse ingestion (an outbox
pattern, distinct from `export-langfuse --sync`'s direct push).

```bash
evalrx backfill-langfuse outputs/qwen3.5-2b/chartqa --dry-run
```

`run_dir` (positional, required) and `--dry-run` (inspect without writing an
outbox) are the only flags. Prints `trace=… events=… published=… pending=…`.
