# Benchmark matrix: model family × modality × dataset

The full diagnosis chain — Stage 0 baseline → agent-directed M1–M4 investigation
→ M5 → repair search and confirmation — runs as a **matrix** over model families,
three input modalities and the benchmark datasets of each modality, through one
code path ([`_common/run.py`](_common/run.py)). Each `<modality>/<family>/`
directory is one cell family: a compose file whose services are the sizes, with
the dataset as a runtime variable.

```
examples/benchmark/
├── _common/            the code: run.py (CLI) · models.py (matrix) · tasks/ (datasets) · runner.py (loop wiring)
├── docker/Dockerfile   ONE multi-stage file: base → qwen | gemma | nemotron | gemma_jax (docker-compose.build.yml builds all)
├── .env.example        host mount sources (copy to .env; every leaf links to it)
├── vlm/ _data/ {qwen,gemma,nemotron}/     image + text   : chartqa, spatial457, pope_{random,popular,adversarial}
├── llm/ _data/ {qwen,gemma,nemotron}/     text only      : the nine band-located slices of dataset_selection
└── alm/ _data/ {qwen,gemma,nemotron}/     audio + text   : mmau, mmsu, audiocaps_hallu, af_reasoning_mcq
```

Each modality also has a `gemma_jax/` leaf: the Gemma 4 E2B / E4B services on
`--backend jax_local` (see the design rules below).

## The matrix

`--model` is the **size key**; `models.py` maps (size, modality) to the registered
spec. Same checkpoint, different modality = different spec only where the loader
differs (Qwen3.5 text tower vs vision tower); Gemma 4 is one spec for all three.

| size key (`--model`) | family | LLM | VLM | ALM | GPUs | hf_local spec(s) |
|---|---|---|---|---|---|---|
| `qwen3.5-2b` | Qwen | ✓ | ✓ | — | 1 | `qwen3.5-2b` / `qwen3.5-2b-vl` |
| `qwen3.5-4b` | Qwen | ✓ | ✓ | — | 1 | `qwen3.5-4b` / `qwen3.5-4b-vl` |
| `qwen3.5-9b` | Qwen | ✓ | ✓ | — | 1 | `qwen3.5-9b` / `qwen3.5-9b-vl` (the "8B" is the 9B) |
| `qwen3-omni-30b-a3b` | Qwen | — | — | ✓ | 2 | `qwen3-omni-30b-a3b-instruct` |
| `gemma-4-e2b` | Gemma 4 | ✓ | ✓ | ✓ | 1 | `gemma-4-e2b-it` |
| `gemma-4-e4b` | Gemma 4 | ✓ | ✓ | ✓ | 1 | `gemma-4-e4b-it` |
| `gemma-4-12b` | Gemma 4 | ✓ | ✓ | ✓ | 1 | `gemma-4-12b-it` (Unified, encoder-free; audio native) |
| `nemotron-3-nano-4b` | Nemotron 3 | ✓ | — | — | 1 | `nemotron-3-nano-4b` (BF16; `-fp8` for `--backend endpoint`) |
| `nemotron-3-nano-omni-30b-a3b` | Nemotron 3 | — | ✓ | ✓ | 2 | `nemotron-3-nano-omni-30b-a3b-reasoning` (BF16; `-fp8` for endpoint) |
| `gemini-3.7-flash` | Gemini (API) | ✓ | ✓ | ✓ | 0 | `gemini-3.7-flash` (thinking floor `low`) |
| `gemini-3.6-flash` | Gemini (API) | ✓ | ✓ | ✓ | 0 | `gemini-3.6-flash` |
| `gemini-3.5-flash` | Gemini (API) | ✓ | ✓ | ✓ | 0 | `gemini-3.5-flash` |
| `gemini-3.5-flash-lite` | Gemini (API) | ✓ | ✓ | ✓ | 0 | `gemini-3.5-flash-lite` |
| `gemini-3.1-flash-lite` | Gemini (API) | ✓ | ✓ | ✓ | 0 | `gemini-3.1-flash-lite` |
| `gemini-3.1-pro-preview` | Gemini (API) | ✓ | ✓ | ✓ | 0 | `gemini-3.1-pro-preview` (thinking floor `low`) |
| `gemini-2.5-flash` | Gemini (API) | ✓ | ✓ | ✓ | 0 | `gemini-2.5-flash` (`thinking_budget` 0) |
| `gemini-2.5-flash-lite` | Gemini (API) | ✓ | ✓ | ✓ | 0 | `gemini-2.5-flash-lite` (`thinking_budget` 0) |
| `gemini-2.5-pro` | Gemini (API) | ✓ | ✓ | ✓ | 0 | `gemini-2.5-pro` (thinking cannot be disabled; budget 128) |

`python -m _common.run --list` prints the same table from the code.

Gemini 3.1 Pro uses the official API id
[`gemini-3.1-pro-preview`](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-pro-preview).
Its minimum thinking level is `low`; thinking cannot be disabled. This model
is configured for all three modalities; live benchmark validation is pending.

Gemma 4 12B **does** take audio (the model card lists audio on E2B, E4B and 12B;
the 12B is the encoder-free "Unified" variant), so it sits in the ALM row; drop
it from `SIZES["gemma-4-12b"].specs` if it should stay out.

The Gemini rows are **closed-weight API models** (Google Gen AI API through the
official `google-genai` SDK, `--backend gemini`, forced for the family). Every
listed model card names text, image, video, audio and PDF as inputs, so one
api-only spec per model id fills all three modality cells; no GPU is reserved
(`gpus` 0), the key comes from `GEMINI_API_KEY` in `examples/benchmark/.env`.
What the family cannot do: expose internals or logprobs (Gemini returns none
for the 3.x models), so `calibration` runs on its verbalized channel only,
`logprob_entropy` is skipped, and the fix ladder is **clamped to L2** —
`--fix-tier L3a/L3b` prints the clamp and searches L0 → L1 → L2.

### Datasets

| modality | `--dataset` | slice | scoring | default rows |
|---|---|---|---|---|
| vlm | `chartqa` (default) | ChartQA test, human-authored | normalised exact match, 5 % numeric tolerance | 256 (+128 val) |
| vlm | `spatial457` | Spatial457 L5_6d_spatial | normalised exact match | 256 (+128 val) |
| vlm | `pope_random` / `pope_popular` / `pope_adversarial` | POPE COCO object hallucination, 1 present + 1 absent question per image (split = how the absent object is sampled) | Yes/No | 1000 |
| vlm | `charxiv_rq` | CharXiv validation split, the reasoning question of each chart | normalised exact match, numbers by exact value (stricter than the benchmark's model judge) | 1000 |
| vlm | `babyvision_choice` / `babyvision_blank` | BabyVision, split by answer kind: multiple choice (2 to 6 options) / fill-in | option letter / the answer's items in order, pairings in any order (stricter than the benchmark's model judge) | 135 / 253 |
| llm | `bbh_causal_judgement` (default), `bbh_word_sorting`, `bbh_tracking7`, `cruxeval_output`, `bamboogle`, `minervamath`, `supergpqa_law`, `supergpqa_economics`, `supergpqa_medicine_hard` | the band-located slices in [`evalrx/benchmark/tasks/llm/catalog.py`](../../evalrx/benchmark/tasks/llm/catalog.py) | each slice's own grader on the extracted answer | 256 |
| llm | `hotpotqa_gepa` | the GEPA test split of HotpotQA (fullwiki/train, seed-1 sample, arXiv:2507.19457) with the dataset's own 10 candidate paragraphs in-prompt; val = the disjoint GEPA train pool | SQuAD-normalised exact match | 300 (+150 val) |
| llm | `gsm8k` | a seeded 500-of-1,319 sample of the GSM8K test split (grade-school multi-step word problems) | numeric exact match on the `Answer:` line | 500 (+250 val) |
| alm | `mmau` (default) | MMAU test-mini, 4-way MC | option letter | 256 (+128 val) |
| alm | `mmsu` | MMSU: 47 spoken-language perception/reasoning tasks (official 5,000-row `train`-named evaluation split; deterministic sample by default) | option letter | 256 |
| alm | `audiocaps_hallu` | AudioCaps object hallucination (Random) | Yes/No | 300 (+150 val) |
| alm | `af_reasoning_mcq` | NVIDIA Audio Flamingo's AF-Reasoning-Eval (AQA-MCQ): 4-way MC requiring discrimination among closely related choices; audio via the `gijs/clothoaqa` mirror of Clotho-AQA | option letter | 76 (fixed eval set; census) |

Every dataset is frozen to `<modality>/_data/<dataset>/manifest.json` (+ `images/`
or `audio/`) the first time a cell of that modality needs it, with the same seeded
sample the `m1_m5` examples use; the manifest protocol is modality-blind
(`prompt`, `image`, `audio`, `answers`, `task`), so one `build_cases` /
`score_case` serves all three.

### Data split (`--held-out`)

By default every run's cases are split deterministically 50/50 into
**explore / confirm** (stratified by label, seed 20260818): M1–M4 work on
explore (M4 in-cycle), the fix ladder searches and selects on explore, and
CONFIRM is reserved for the single frozen-winner validation. The non-census
datasets additionally freeze `manifest_val.json` — a fresh, disjoint sample of
half the main slice — which the default run does **not** touch.

`--held-out` puts that validation set to work: it is labeled by its own
Stage-0 pass, M4 verifies each proposed hypothesis ONCE there (a holdout
re-probe with the last cycle's pinned analyzers), and the fix ladder is
searched and its winner selected there — while the main batch keeps its full
explore/confirm split and the frozen winner is still scored exactly once on
CONFIRM. So hypothesis verification and fix development never share cases with
the final significance gate, and the validation data costs no confirm power.

## Design rules (why the tree looks like this)

* **The image is keyed by the family's runtime stack, never by size or dataset.**
  Size = `--model`, dataset = `--dataset`; both are runtime arguments to the same
  image. `qwen` and `gemma` are the `base` stack (torch 2.13 cu129 + transformers
  5.15). `nemotron` is the first family whose pins differ: its checkpoints need
  the repo's own code (transformers' native `nemotron_h` generated only newline
  tokens on the 4B), that code hard-imports `mamba_ssm`, and the Mamba kernels
  ship prebuilt wheels only up to torch 2.10 (the sdist needs `nvcc`) — so its
  stage is torch 2.10 cu126 + transformers 4.57 + the Dao-AILab/state-spaces
  wheels. One Dockerfile, one stage per family, split on evidence. Two more
  facts about that repo code live in `hf_local` as family shims
  (`HFLocalModel._apply_family_shims`): `generate()` must not pre-build a
  `DynamicCache` (the repo builds its hybrid Mamba cache only when none is
  passed — without the shim it recomputes every step at ~2 tok/s) and generation
  must also stop on the tokenizer's `<|im_end|>` (the template's turn end;
  `generation_config` only lists `</s>`, so every answer padded to the cap).
  The remote class has no SDPA dispatch, so nemotron sizes default to eager.
* **`gemma_jax` is a leaf, not a family.** `<modality>/gemma_jax/` runs the
  Gemma 4 E2B / E4B sizes through `--backend jax_local` (Google DeepMind's
  `gemma` library on Flax; `docs/design_jax_backend.md`). Sizes, specs, datasets
  and `_common/run.py` are the gemma family's, so `models.py` has no new row;
  what differs is the runtime stack, hence its own stage (`gemma_jax`:
  python 3.12 + `jax[cuda12]` + gemma 4.0.1 + CPU torch, image
  `evalrx-bench-gemma-jax`) and its own `outputs/`, so a JAX run never lands in
  the `hf_local` run directory of the same `--model`. Weights come from a local
  Orbax mirror (`EVALRX_JAX_CKPT` in `.env`, mounted at `/ckpt`) or, without
  one, from the public `gs://gemma-data` bucket. The backend reads internals
  but the fix ladder is clamped to L2 for now, and there is no 12B service
  (no JAX class upstream).
* **The default backend is `endpoint` for every modality** (`_common/models.py`
  `DEFAULT_BACKEND`): an OpenAI-compatible server at `--base-url` (default
  `http://host.docker.internal:8020/v1`, i.e. a vLLM server on the host; serve
  the size's endpoint spec, or its hf_local spec when it has none) — vLLM 0.27
  serves the multimodal families too, so image/audio cells run served as well.
  `--backend hf_local` puts a cell back in-process (in-process transformers:
  white-box capture and the L3a/L3b paper-method fix candidates); `--backend
  endpoint` serves an image/audio cell (images and audio carried as `image_url` /
  `input_audio`); `--backend gemini` is the Gemini family's only backend (Google
  Gen AI API; images and audio as inline parts) and is forced whatever the flag
  says. Note the API backends clamp the fix ladder to L2, so a served text cell
  never searches L3a/L3b. The two 30B-A3B omni models need `--device auto` over two 48 GB cards
  (`CUDA_VISIBLE_DEVICES=a,b`; their services already pass `--device auto`).
* **Thinking OFF on every model.** Every spec in the matrix sends
  `enable_thinking=False` on each template render (Qwen3.5, Gemma 4, Nemotron 3
  all default ON otherwise); `--enable-thinking` flips it for one run. Gemini
  cannot always switch thinking off, so the runtime sends each model's
  **floor**: `thinking_level=minimal` on 3.6/3.5/3.5-lite/3.1-lite, `low` on
  3.7-flash and 3.1-pro-preview (their lowest), `thinking_budget=0` on
  2.5-flash / flash-lite and 128 on 2.5-pro.
  `--thinking-level {minimal,low,medium,high}` / `--thinking-budget N`
  name a setting explicitly; `--enable-thinking` leaves the API default. A model
  that rejects the config falls back to the default once, logged, and the
  served `model_version` is written to `baseline.json` because a stable id is
  re-pointed silently.
* **API backends stop the fix ladder at L2.** Every L3a repair in the catalog
  runs a white-box executor (contrastive decoding over corrupted inputs,
  attention-guided crops) and L3b hooks the forward pass, so on `endpoint` and
  `gemini` the runner clamps `--fix-tier` to L2 (`summary.json` records the
  effective `fix_tier`) instead of ending every run with a "recommend L3b" it
  cannot act on.
* **Text prompts go through the chat template.** `hf_local` used to tokenise a
  text-only spec's prompt verbatim (completion mode), so Qwen3.5 opened its own
  `<think>` block and ran 8192 tokens on a causal-judgement item; the runner sets
  `RuntimeConfig(apply_chat_template=True)` (new, opt-in, off by default for
  everyone else), which renders one user turn with the spec's
  `enable_thinking=False`. Multimodal specs always did this — `hf_local` has two
  encode paths chosen by the SPEC, not the task (`_encode` for text specs,
  `_encode_vlm` for any spec with vision/audio, so Gemma 4 / Qwen3.5-VL take the
  processor template even on LLM datasets); a template bug can sit in one path
  only, so check both. `tests/test_models/test_hf_local_chat_template.py` pins
  the two paths to identical template kwargs.
* **Decoding:** short-answer tasks (vlm, alm) are greedy at 64 tokens; the llm
  tasks sample at T=0.6 / top_p 0.95 / top_k 20 with a 2048-token cap and a
  5-sample baseline noise model in the fix stage, like `llm_benchmark`. Serial
  in-process generation is ~an order of magnitude slower than `llm_benchmark`'s
  vLLM endpoint (~29 tok/s on the 2B; ~25 s per causal-judgement item), so the
  llm default is 256 rows, not a census; `--backend endpoint` is the fast path
  when a vLLM server is up.
* **Judge/coder defaults to Claude `sonnet` at medium effort** (CLI
  defaults; the compose commands no longer pin a judge, so `EXTRA_ARGS` can
  still override). `--judge-provider codex` restores Codex `gpt-5.6-terra`;
  the Codex npm package, Node runtime, and authenticated `CODEX_HOME` are
  mounted through `.env`.
* **Nemotron's FP8 checkpoints** (`nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8`,
  `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8`) are ModelOpt exports:
  transformers has no ModelOpt quantizer and refuses fp8 below compute
  capability 8.9 (the lab's A6000/A100 are 8.6/8.0). They are registered as the
  **endpoint** resolution of their cells (serve with vLLM ≥ 0.20); `hf_local`
  loads the BF16 siblings, which are the same weights before quantization.
* **Thinking leaks are model behaviour, not a harness bug:** Gemma 4's template
  defaults `enable_thinking` to false and the spec sends it explicitly, yet 3/8
  MMAU generations still opened a `thought` channel and hit the 64-token cap.
  `termination_audit` / `answer_extraction_audit` are pinned for exactly that.
* **Agentic diagnosis is the default.** The controller chooses its next action,
  selects available probes, and can request custom analysis using the task and
  observed failures. No mode flag is required. `--max-actions` optionally changes
  the default budget of 12 decisions. See [agentic diagnosis](../../docs/agentic_benchmark.md)
  for confirmation isolation and legacy fixed-protocol replay.

### Held-out isolation during the fix stage

The repair coder (`claude -p` with `Bash Edit Write Read`) and the coded-pipeline
sandbox both run from a workspace *inside* the run directory, and by the time the
fix stage starts that directory holds per-case labels for every case, CONFIRM
included (`baseline.json`, `logs/report/discovery_cases.json`, the `case_record`
events, the M1 signal tables — `gold_yes` is the gold answer on a yes/no task —
and the M5 workspace). `run_fix_isolated` in `_common/runner.py` therefore holds
every file the run has written so far in memory and off disk for the duration
of `run_fix`, then restores it byte-for-byte; `fix_quarantine.json` in the run
directory names what was hidden. This complements the prompt-level withholding
(EXPLORE-only examples, no gold in any fix payload), it does not replace it.

Not covered: the dataset manifest on the `data/` bind mount still carries the
`gold` column, and a root process in the same container can read it. Hiding
that needs uid separation for the coder/sandbox or host-side label delivery.

## Run

```bash
cp examples/benchmark/.env.example examples/benchmark/.env      # tealab: mount sources on /tealab-data
docker compose -f examples/benchmark/docker/docker-compose.build.yml build   # all five images

cd examples/benchmark/vlm/qwen
EXTRA_ARGS="--baseline-only --limit 8" docker compose run --rm qwen3.5-2b      # per-cell smoke (no judge)
DATASET=spatial457 CUDA_VISIBLE_DEVICES=2 docker compose run -d --name vlm-qwen35-4b-spatial457 qwen3.5-4b
docker logs -f vlm-qwen35-4b-spatial457

cd ../../alm/qwen                                                            # 2-GPU cell
CUDA_VISIBLE_DEVICES=0,2 docker compose run -d --name alm-qwen3omni-mmau qwen3-omni-30b-a3b

cd ../../llm/gemini                                                          # API cell: no GPU, GEMINI_API_KEY in .env
EXTRA_ARGS="--baseline-only --limit 8" docker compose run --rm gemini-3.6-flash
DATASET=bbh_word_sorting CONCURRENCY=8 docker compose run -d --name llm-gemini-3.6-flash-bbh_word_sorting gemini-3.6-flash
```

Useful `EXTRA_ARGS`: `--baseline-only` (download + load + Stage 0, the cheap
per-cell check), `--skip-fix` (M1..M4 only), `--code-only`, `--no-explore`,
`--run-tag smoke`, `--analyzer-max-cases 16`, `--m1-selection judge`,
`--backend endpoint --base-url http://host.docker.internal:8020/v1`; for the
Gemini family `--thinking-level low`, `--thinking-budget 1024`, `--concurrency 8`,
`--request-retries 8`.

Outputs: `<modality>/<family>/outputs/<model>/<dataset>[.<tag>]/` with
`baseline.json` (every Stage 0 output + label), `logs/` (run log, artifacts,
README.txt guide), `explore/`, `summary.json`. The report UI reads the run dir:
`python -m evalrx.cli serve examples/benchmark/vlm/qwen/outputs/qwen3.5-2b/chartqa`.
For a figure rather than the report, [`tools/extract_figure_data.py`](tools/README.md)
turns the same run dir into the numbers a case-study figure prints (JSON, JSONL
or a Markdown write-up), each carrying the artifact it was read from.

### Gemma 4 on JAX (`gemma_jax` leaves)

Gemma 4 E2B and E4B also run on JAX: `--backend jax_local` loads the Orbax
checkpoint through Google DeepMind's `gemma` library instead of transformers,
for text, image and audio inputs. The backend is opt-in and lives in its own
leaves, `<modality>/gemma_jax/`, with its own image (`evalrx-bench-gemma-jax`,
stage `gemma_jax`) and its own `outputs/`.

**1. Weights (once).** The checkpoints are public
(`gs://gemma-data/checkpoints/gemma4-{e2b,e4b}-it`, no credentials). Mirror the
size you run and the tokenizer into one directory, then name it in `.env`:

```bash
gsutil -m cp -r gs://gemma-data/checkpoints/gemma4-e2b-it /path/to/gemma4/     # 17 GB
gsutil cp gs://gemma-data/tokenizers/tokenizer_gemma4.model /path/to/gemma4/
echo 'EVALRX_JAX_CKPT=/path/to/gemma4' >> examples/benchmark/.env
```

The directory is mounted read-only at `/ckpt`. A size with no mirror there is
read from the bucket on every load, which works but is slow.

**2. Docker.** Same shape as every other leaf; only the directory changes:

```bash
docker compose -f examples/benchmark/docker/docker-compose.build.yml build gemma_jax

cd examples/benchmark/vlm/gemma_jax                                          # image + text
EXTRA_ARGS="--baseline-only --limit 8" CUDA_VISIBLE_DEVICES=0 docker compose run --rm gemma-4-e2b
DATASET=chartqa CUDA_VISIBLE_DEVICES=0 docker compose run -d --name vlm-gemma-jax-4-e2b-chartqa gemma-4-e2b

cd ../../alm/gemma_jax                                                       # audio + text
DATASET=mmau EXTRA_ARGS="--baseline-only --limit 8" CUDA_VISIBLE_DEVICES=0 docker compose run --rm gemma-4-e2b

cd ../../llm/gemma_jax                                                       # text only
DATASET=gsm8k EXTRA_ARGS="--baseline-only --limit 8" CUDA_VISIBLE_DEVICES=0 docker compose run --rm gemma-4-e2b
```

Add `--device cpu` to `EXTRA_ARGS` when no card is free. On a GPU the run takes
memory on demand (`XLA_PYTHON_CLIENT_PREALLOCATE=false` is set in the image), so
it can share a card.

**3. Without Docker.** Build the JAX environment beside the repo `.venv` (the
`gemma` library needs Python 3.12 or newer), then call the same CLI from
`examples/benchmark`:

```bash
uv venv .venv-jax --python 3.12
uv pip install --python .venv-jax/bin/python "jax[cuda12]" "gemma==4.0.1" gcsfs
uv pip install --python .venv-jax/bin/python --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv-jax/bin/python -e .

cd examples/benchmark
../../.venv-jax/bin/python -m _common.run --modality vlm --model gemma-4-e2b --backend jax_local \
    --dataset chartqa --data-dir vlm/_data --run-dir vlm/gemma_jax/outputs \
    --model-path /path/to/gemma4/gemma4-e2b-it --limit 8 --baseline-only --no-download
```

For the other cells swap `--modality`, `--dataset` and `--data-dir`
(`alm` / `mmau` / `alm/_data`, `llm` / `gsm8k` / `llm/_data`). `--device cpu`
keeps JAX off the GPUs. `--no-download` reuses the data already frozen under
`<modality>/_data`; this environment has no dataset loaders, so freeze a new
dataset through the Docker image (it installs the `data` extra) or add that
extra to the venv first.

What to expect from this backend today:

* **Sizes:** `gemma-4-e2b` and `gemma-4-e4b`. The library has no 12B class.
* **Stages:** the full chain ran end to end on the vlm / E2B / chartqa cell
  (2026-10-02, see the cell status); the alm and llm cells have run Stage 0
  only. The fix ladder is clamped to L2 on this backend.
* **Thinking:** off only. `--enable-thinking` raises on this backend.
* **Speed:** XLA compiles once per input shape, so the first case of each
  padded length is slow, and on audio every distinct clip length compiles again.

Each leaf's README repeats this for its modality; the design and the measured
facts are in [`docs/design_jax_backend.md`](../../docs/design_jax_backend.md).
[`readme_jax.md`](readme_jax.md) is the step-by-step guide: from zero to a
running cell, switching model / dataset / validation set / agent, and adding
datasets or models.

## Cell status

`baseline` = `--baseline-only` load + Stage 0 succeeded on this cluster; `chain` =
a full M1→fix run completed. Blank = not run yet.

All smokes: `--baseline-only --limit 8`, A6000, 2026-08-21.

| cell | baseline | chain | notes |
|---|---|---|---|
| vlm / qwen3.5-2b / chartqa | ✓ 7/8, 2.0 s/case | | same 256-row sample (seed 5022) as `m1_m5/chartqa_qwen3_5_2b` |
| llm / qwen3.5-2b / bbh_causal_judgement | ✓ 4/8, 25 s/case | | before the chat-template fix: 8/8 at the 2048 cap (greedy) and 4/4 at an 8192 cap (sampled), all starting with `<think>` |
| vlm / gemma-4-e2b / chartqa | ✓ 4/8, 0.8 s/case | | first run 28 s/case = the 10 GB lazy load; the runner now loads before timing |
| llm / gemma-4-e2b / bbh_causal_judgement | ✓ 2/8, 27 s/case | | every output ends in an `Answer:` line |
| alm / gemma-4-e2b / mmau | ✓ 5/8, 2.0 s/case | | audio through the generic hf_local encode; 3 `thought`-channel truncations |
| llm / nemotron-3-nano-4b / bbh_causal_judgement | ✓ 4/8, 6.2 s/case | | remote code on the torch 2.10 stack + the two `hf_local` shims; before them: native 5.15 = newline-only output, remote code without shims = right text then `<|im_end|>` padding to the cap at 2 tok/s (249 s/case) |
| vlm / gemma-4-e2b / chartqa (`gemma_jax`) | ✓ 131/256, 1.1 s/case | ✓ FIXED +0.211 | `jax_local` in Docker on one shared A100, 2026-10-02, 2 h 10 min end to end: 3 M1 analyzers, 3 hypotheses, 1 verified (arithmetic over two chart values), L1 `bind_target_element_first` 66→93 of 128 CONFIRM pairs, e=1379. Two backend bugs found by a 16-row shakedown first and fixed before this run: concurrent probes broke kauldron's global type-check scope (adapter calls now serialised) and the sampler seed was a constant (every sampled generation identical) |
| alm / gemma-4-e2b / mmau (`gemma_jax`) | ✓ 3/4, 29.5 s/case | | as above; every clip length recompiles; one row differs from the CPU run (`thought` preamble there) |
| llm / gemma-4-e2b / gsm8k (`gemma_jax`) | ✓ 4/4, 12.8 s/case | | as above; sampled at T=0.6 |
| alm / qwen3-omni-30b-a3b / mmau | | | needs two free 48 GB cards |
| vlm+alm / nemotron-3-nano-omni-30b-a3b | | | needs two free 48 GB cards; remote-code processor path unexercised |
