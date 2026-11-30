# Architecture

EvalRX is structured as a small framework substrate plus extension points.
The goal is to make LLM/VLM evaluation feel like using sklearn estimators:
objects are composable, parameters are explicit, capabilities are discoverable,
and outputs follow a common shape.

## Package Layout

```text
evalrx/
+-- core/              # stable contracts and shared substrate
+-- specs.py           # model identity registry
+-- models/            # model composition, runtime backends, compatibility shims
+-- analyzers/         # analyzers grouped by capability (attention, lens, uncertainty, …)
+-- probing/           # analyzers as tools: catalog, availability, routing, calls by name
+-- wsp/               # weight edits: build, apply/restore, controls, structure
+-- datasets/          # loaders that produce FailureCase / CaseBatch
+-- stats/             # statistical tests: McNemar, e-value, bootstrap CI, Friedman
`-- eval_agent/        # automated diagnosis loop + selective-inference orchestration
```

## Core Contracts

### Two paths to a `Model`

```text
# Public on-ramp — user brings their own already-loaded HF causal LM
evalrx.wrap(model, tokenizer)  ->  HFLocalModel

# Curated path — load a registered checkpoint by key
evalrx.load("qwen2.5-7b-instruct")  ->  HFLocalModel
```

Both paths return the same `HFLocalModel`: capabilities are inferred from the
live model in the `wrap()` case, and read off the spec in the `load()` case.
`wrap()` also applies attention fix-ups automatically (eager mode is required to
capture attention weights; sdpa/flash return `None`).

### `ModelSpec`

`ModelSpec` describes what a model is, not how it is run. It stores identity and
architecture facts such as model family, Hugging Face repo, decoder-layer paths,
vision-token handling, MoE flags, reasoning flags, and attention semantics.

Specs live in `evalrx.specs` and are intentionally torch-free.  When
`wrap()` is used, a minimal spec is inferred at runtime from `model.config` via
`evalrx.models.backends.hf.inference.infer_spec` — no registry entry is required.

**Modality is a set, not a class fork.** A spec declares modalities by the
components it carries — `vision` adds `"image"`, `audio` adds `"audio"`,
`video` adds `"video"` — so an *omni* model (Qwen3-Omni reference) is just a
spec with more than one. Analyzers match on `model.modalities`, and `Inputs`
carries `image` / `audio` / `video` slots beside the prompt:

```python
omni = compose("qwen3-omni-30b-a3b-instruct", "api", rt)
omni.modalities    # frozenset({'text', 'image', 'audio', 'video'})
spec.is_omni       # True;  the audio-only Captioner -> {'text', 'audio'}
```

The thinker (text-emitting multimodal LM) is what failure analysis hooks; the
talker (speech out) is out of scope.

### `Backend`

`Backend` describes how a model is run. Backends declare the capabilities they
can provide and build concrete `Model` objects from a `ModelSpec`.

Current backend categories:

| Backend | Purpose |
|---|---|
| `hf_local` | Local Hugging Face execution with internals capture. |
| `api` | Black-box generation through an injected API function. |
| `vllm_offline` | Planned high-throughput offline inference backend. |

Capabilities belong to the backend because the same model identity can expose
different information under different runtimes — `compose()` negotiates them
up front, before any weights load:

```python
from evalrx import compose, RuntimeConfig
from evalrx.core import Capability

# 1) API / black-box (also covers a `vllm serve` endpoint). Reuse your own engine:
from evalrx.models.backends import call_vision_api_generate_fn
rt = RuntimeConfig(generate_fn=call_vision_api_generate_fn(my_call_vision_api))
api_model = compose("qwen3-vl-8b-instruct", "api", rt)         # caps: GENERATE, TOOL_CALLS

# 2) Local white-box, full internals (forces eager when attention is requested):
wb = compose("qwen3-vl-8b-instruct", "hf_local", want={Capability.ATTENTION})

# 3) Wrong ask fails immediately, before any weights load:
compose("qwen3-vl-8b-instruct", "api", want={Capability.ATTENTION})   # -> CapabilityError
```

Module paths in a spec are *hints*: the white-box backend **discovers** the
real decoder-layer `ModuleList` at load time (`models/backends/hf/discover.py`) instead
of trusting a hardcoded path — robust across transformers releases and the
doubled-`.model.` / no-`.model` / fused-experts traps.

### `Model`

`Model` is the runtime object analyzers consume. It exposes:

```python
model.generate(inputs, **kwargs) -> str
model.generate_batch([inputs, ...], **kwargs) -> list[str]   # same order as the inputs
model.forward(inputs, capture={...}, spec=None) -> Trace
```

`generate_batch` is the call for several independent questions. Each backend
answers it the fastest way it has: `hf_local` runs left-padded batches of
`RuntimeConfig.batch_size` inputs (32 by default, halved on a CUDA
out-of-memory error), and `vllm_offline` hands the engine the whole list. Any
other model calls `generate` for each input, `Model.concurrency` at a time: 1 by
default, `RuntimeConfig.concurrency` for the `api` backend, and whatever a
`Model` subclass that calls an endpoint sets on itself. `try_generate_batch`
returns an input's exception in its place, for a caller that must keep the other
answers. `logprobs_batch` is the same call for `logprobs`.

`hf_local` builds a batch by encoding every input on its own, exactly as a
single call does, and stacking the encodings: token-level tensors are padded on
the left, image and audio tensors are concatenated. A long list is encoded a
window of four batches at a time, and inputs with and without an image batch
separately. A text-only spec always batches. A multimodal family batches once it is listed in
`BATCHED_MULTIMODAL_FAMILIES` (`models/backends/hf/model.py`), which means its
batched answers were compared with one-at-a-time answers on a real checkpoint in
float32 and came out identical; an unlisted family, and inputs whose media
tensors do not stack, run one at a time.

No stage owns a thread pool for the model under test. A stage hands over the
questions that do not depend on each other and the model decides how many run
at once.

The decoding a model is deployed with lives in `RuntimeConfig.sampling`
(`do_sample`, `temperature`, `top_p`, `top_k`). `hf_local` and `jax_local` apply
it to every call that passes none of its own, so an analyzer that calls
`generate` with no arguments probes the model under the settings its cases were
labelled with.

A sampling model can answer one case both ways, so one answer labels the case
by chance. `CaseDiscoveryAgent(n_samples=k)` draws `k` answers per case in one
batch and labels the case by their majority; `case.observed` is an answer that
earned that label and `case.metadata["discovery_votes"]` holds the count. The
benchmark runner uses five when the task samples and one when it decodes
greedily (`--label-samples`).

An answer picked to agree with the label is not a fair sample of the model, so
discovery also keeps the first answer it drew, and `recorded_draw(case)` returns
it (or `case.observed` when the case has one answer). The fix stage reads
`recorded_draw` wherever it compares against the unmodified model: the baseline
rate, the answer a coded pipeline's plain call is replayed from, and the answer
a guarded candidate falls back to. `case.observed` is what the label describes;
`recorded_draw(case)` is what the model says when asked once.

`forward` returns a `Trace`, which is the common carrier for captured internals
such as tokens, token ids, attentions, hidden states, logits, and backend-specific
extras.

### `Analyzer`

`Analyzer` is the EvalRX analogue of an sklearn estimator. It has explicit
constructor parameters, declares required capabilities, and returns a `Result`.

An analyzer that asks the model several questions per case writes them as a
per-case probe: a generator that yields an `Ask` wherever it needs answers and
returns the case's row. `run_probes` advances every case's probe together and
sends each round to `model.generate_batch`, so the code reads as one case at a
time and runs as batches:

```python
from evalrx.core.analyzer import Analyzer, Ask, Probe, run_probes

class MyProbe(Analyzer):
    def _run(self, model, cases):
        rows = run_probes(model, [self._probe_case(case) for case in cases])
        ...

    def _probe_case(self, case) -> Probe[dict]:
        direct, reasoned = yield Ask([case.inputs, with_suffix(case.inputs, COT)])
        (checked,) = yield Ask([follow_up(case.inputs, reasoned)])   # needs the answer above
        return {"sample_id": case.id, ...}
```

To read the answer a case was labelled on, use `labelled_answers(model, cases)`:
it returns `case.observed` and asks only for the cases that carry none. An
analyzer that compares that answer against a re-ask under a changed prompt asks
for a fresh control instead, because the labelled answer is the one the FAIL
cases were selected on.

```python
analyzer = SomeAnalyzer(**params)
result = analyzer.run(model, data)
```

Analyzers should not depend on concrete model classes. They should depend on
the `Model` protocol, requested captures, and `Trace` fields.

### `Capability`

`Capability` is the matching vocabulary between analyzers and runtimes.

An analyzer declares:

```python
requires = frozenset({Capability.ATTENTION})
```

A backend/model declares:

```python
capabilities = frozenset({Capability.GENERATE, Capability.ATTENTION})
```

The registry can then list compatible analyzers for a model, and `compose(...,
want=...)` can fail early before loading weights.

### Looped models

A looped transformer runs one block of its layers several times per token and
reads the number of passes from its config at every forward. A spec declares
this with `ModelSpec.loop`, a `LoopSpec` that names the config attribute holding
the count and the counts the checkpoint may run with (`dory1.0-4b`: 1 to 4;
`tml-d24-varloop`: 1 to 5; `inkling-2-mini`: fixed at 3).

- `RuntimeConfig.arch["loop_passes"]` sets the count for a whole run. It is
  checked against the spec before any weight is read.
- A spec with more than one count grants `Capability.LOOP_PASSES`, and
  `model.at_loop_passes(n)` is a context manager that runs the calls inside it at
  `n` passes and then restores the count. `loop_contrast` uses it to re-ask each
  case at every other count, and `pass_lens` to read the answer token's
  distribution at each count (a run at `k` passes is the run's own pass `k` read
  through the output section). `pass_patching` writes the state entering the
  last pass of a run at another count into the run's own last pass, one group
  of positions at a time, to see which positions carry the difference.
- A looped forward returns one hidden state and one attention map per layer
  execution, not per layer module, and a hook on a looped layer fires once per
  pass. White-box reads and edits are therefore addressed by execution step:
  step `s` is the `s`-th layer execution of a forward (`evalrx.core.execution`,
  `ExecutionPlan`), which on a plain decoder is layer `s`. `residual_hooks`,
  `batched_patch` and the attention tap take steps, and a looped spec's
  `Trace.extras["execution"]` lists them (`[layer, pass]` per step).
- A white-box analyzer runs on a looped model only when it declares
  `execution_steps = True`. One that does not is refused there instead of
  reading the wrong executions. All but three declare it. `head_attribution`
  stays closed (`looped_stack_reason`): it splits the answer margin into the
  heads' writes, and on a looped model a write of an earlier pass does not reach
  the final residual unchanged. `opera` and `vcd` are stubs with nothing to move.
- `mixer_hooks` (the heads' outputs, read or overwritten) takes steps too, so
  `path_patching` names a sender by its execution (`L7@2.H3`). `causal_trace`
  does not look for the media hand-off inside a pass before the last: each later
  pass starts again from the state before the loop, which stays corrupted, so a
  restore there is partial by construction.
- A capture reads what the layer reads. At the first layer of a pass that is not
  the previous step's output: Dory adds its input section's output back in, and
  Inkling 2 restarts each pass from the state before the block.
- An Inkling 2 layer also reads block states and, from the second pass on, the
  previous pass's messages. A residual write there carries the position's whole
  site state (hidden state, block states, what the previous pass left for the
  messages; `residual_hooks(..., carried=True)` captures it), and the hooks
  hand the written block states to every later layer that reads them, because
  the model keeps them in its own loop (`_internals/carried.py`). A side-state
  layout the hooks do not know is refused (`Analyzer.writes_residual`). Its
  attention has per-token sinks, which the tap does not reproduce.
- `Analyzer.config_gap(model)` says why an analyzer, configured as it is, has
  nothing to run on a model that has every required capability (`None` by
  default). The triage gate asks before it spends anything. `pass_patching`
  answers for a donor pass count the model does not offer, and for a single
  pass on Inkling 2, which reads no messages and so has a state of another
  shape.

`ModelSpec.answer_prefix` is text appended to the rendered generation prompt, for
a chat template that has no switch to turn thinking off. The Inkling 2 loop specs
use it to open a text message, so the model does not start with a thinking
message. `answer_stop` names tokens that end the generation where that message
closes; no registered spec sets it.

`ModelSpec.turn` (`TurnSpec`) describes a model that writes several messages per
turn, each closed by one token. With it `hf_local` generates to the end of the
turn and `generate` returns the content of the last answer message, not the
thinking messages or earlier answer messages before it. On a multi-step question
the Inkling 2 loop model reasons inside the opened message and then writes a
second text message with the answer alone, so the last message is the one a
scorer should read. `logprobs` stops at the end of the first message.

### `FailureCase`

`FailureCase` is the common data unit. It is meant to hold inputs, labels,
provenance, metadata, and agent trajectories. Datasets should produce
`FailureCase` or `CaseBatch`; analyzers should accept those types in addition to
plain strings where appropriate.

### `Result`

`Result` is the common output object. It separates:

- a short human-readable summary,
- structured `findings` for agents and downstream code,
- optional heavy artifacts such as plots, tensors, or tables.

## Why This Shape Works

The design keeps common failure modes contained:

- Adding a new model family should usually mean adding a `ModelSpec`, not
  rewriting analyzers.
- Adding a new runtime should usually mean implementing a `Backend`, not
  changing model identity.
- Adding a new analysis should usually mean implementing an `Analyzer` that
  requests capabilities, not adding methods to every model.
- Agent tooling can discover what is possible from registries instead of reading
  source code or hard-coding model names.

## eval_agent — automated diagnosis pipeline

`eval_agent/` implements a multi-stage automated diagnosis cycle on top of the
core contracts described above. Two loops are available — the same M1-M4
stages, two different orchestration strategies:

```text
VLDiagnoseLoop  (loop/diagnose.py — protocol-guided, stops on verified hypothesis)
  ExperimentProtocol  ← user's NL description of what to investigate
       │
  M1 · ProbeAgent         detect model kind → run ranked analyzers;
                          protocol.probe_hints() boosts relevant analyzers
  M2 · StatsAnalysisAgent protocol-aware; LLM judge writes conclusion + evidence chain
  M3 · DiagnosisAgent     judge.generate(report) → Hypothesis list
  M4 · HypothesisTester   statistical test + protocol consistency check
       │
  loop exits when M4 finds a SUPPORTED + protocol-consistent hypothesis
       │
  M5 · SurgeryAgent       called once post-loop on the best verified hypothesis

The cycle above is the default policy, FixedOrderPolicy (loop/fixed.py).

VLDiagnoseLoop(policy=JudgePolicy(judge))  (loop/judge/policy.py — judge-decided, same M1-M4 stages)
  A CLI judge picks the next tool (run_probe / run_stats / explore_data /
  cluster_failures / search_probes / propose_hypotheses / test_hypothesis /
  run_surgery / run_fix / stop) each turn from an EvidenceBoard, instead of a
  fixed cycle. The host — not the judge — enforces tool call caps,
  preconditions, and the stop-gate (declaring success requires an
  actually-tested, supported, protocol-consistent hypothesis). See
  [quickstart](quickstart.md#agentic-diagnosis-loop).
```

The agent touches models only through the `Model` protocol and stores all
evidence in a `Store`.

`.run()` on both loops returns the same class, `AutoDiagnoseReport`
(`loop/report.py`). Each loop populates only the fields relevant to what it
ran — see [Stage Input/Output Reference](stage_io.md#loop-level-output) for
the full field table.

### Package layout

```text
eval_agent/
├── loop/                 the diagnosis loop and who picks its next step
│   ├── diagnose.py       VLDiagnoseLoop — configuration and the run phases
│   ├── stages.py         Stages — runs and records M1, explore, M2, M3, M4 (no loop reference)
│   ├── partition.py      split_cases — the EXPLORE / CONFIRM / TEST partition
│   ├── state.py          Policy (next-step contract), RunState (what a run carries)
│   ├── fixed.py          FixedOrderPolicy — M1→M4 cycles, the default
│   ├── judge/            JudgePolicy — judge-decided M1-M4 (see below)
│   ├── report.py         AutoDiagnoseReport — the one report class both policies return
│   ├── fix.py            run_fix orchestration: fix targets, tier ladder, EXPLORE→CONFIRM
│   └── metadata.py       shared run-provenance + logging-wiring helpers
├── runlog/               a run's output directory and event log (README.md: the layout)
│   ├── context.py        RunContext, Trial — single owner of a run's output directory
│   ├── logger.py         RunLogger — run.json + per-stage M<n>/log.json event log
│   ├── entries.py        what each logged event records, one pure function per event
│   ├── files.py          atomic JSON writes, inlined sandbox workspaces, saved artifacts
│   ├── tracing.py        each logged event mirrored into Langfuse
│   ├── schema.py         published event JSON Schema (run_log.schema.json)
│   ├── narration.py      live terminal narration of a run
│   └── instrumentation.py  InstrumentedModel — logs each analyzer call to the model
├── hypothesis.py         Hypothesis, HypothesisStatus — shared across M3/M4/M5
├── store.py              Store / InMemoryStore / JsonlStore
└── stages/               ← M1, M3, M4, M5 stage implementations (M2 lives in evalrx.analysis)
    ├── probe.py          M1  StrategyProbe
    ├── probe_agent.py    M1  ProbeAgent
    ├── protocol.py       M1  ExperimentProtocol, ProbingSchema
    ├── diagnosis.py      M3  DiagnosisAgent, DiagnosisResult
    ├── surgery.py        M5  SurgeryAgent, InterventionResult
    ├── experiment_writer.py  M5  ExperimentWriter
    ├── experiment_code.py    M5  reading + static checks of the code it writes
    ├── fix/              M5 (post-loop) tiered repair
    │   ├── agent.py       FixAgent — orchestrates the modules below
    │   ├── types.py       FixCandidate, FixValidation, FixOutcome, FixContext
    │   ├── proposal.py    FixProposer — candidates per tier; BUILTIN_SPECS,
    │   │                  CONDITIONAL_DEFAULTS (built-in repairs as data)
    │   ├── codegen.py     PipelineCoder — writes/runs/repairs coded pipelines
    │   ├── validation.py  CandidateValidator, Baseline — runs candidates by kind,
    │   │                  paired test against the baseline
    │   ├── verdict.py     verdicts, e-BH survivors, no-fix recommendations
    │   ├── recorder.py    FixRecorder — the only writer to the run logger
    │   ├── descriptions.py  plain-language candidate descriptions
    │   ├── tiers.py       FixTier ladder (L0 runtime → L4 parameter space)
    │   ├── tools.py       L2 tool catalog + PipelineSpec executor
    │   ├── pipeline.py    L2 coded pipelines (sandbox + model bridge)
    │   ├── internals.py   L3b intervention primitives, L4 LoRA repair
    │   └── repair_catalog.py  pre-audited repair capability discovery
    ├── hypothesis_tester.py  M4  HypothesisTester, HypothesisTestResult
    ├── case_discovery.py  CaseDiscoveryAgent — runs candidates through a model,
    │                      labels PASS/FAIL/UNKNOWN (judge or heuristic scorer)
    ├── probe_candidate_generator.py  VLMProbeCandidateGenerator — ProbeLLM
    │                      Macro/Micro question paraphrasing over a fixed
    │                      VLM seed pool (see probe search, below)
    └── probe_search_agent.py  ProbeSearchAgent — wires ProbeSearch (below) to
                           a real model + judge via CaseDiscoveryAgent +
                           VLMProbeCandidateGenerator

evalrx.agent_runtime/  shared CLI-agent runtime (sandbox, codegen, providers,
                            judges, skills) — used by both eval_agent and analysis;
                            imports neither. See "Package Layout" above.

evalrx.analysis/       M2 lives here now (StatsAnalysisAgent, AnalysisModule,
                            stats tool catalog) — usable standalone, not just from
                            the loop. Also: ExploratoryAnalysisAgent, HypothesisAgent,
                            cluster_failures (failure-mode clustering, with
                            opt-in ProbeLLM-style failure-aware embedding +
                            boundary-aware induction), probe_search.py
                            (ProbeSearch — standalone hierarchical MCTS over
                            injected generator/verifier callables; the eval_agent-
                            layer glue that supplies real callables lives in
                            stages/probe_search_agent.py above, since it needs a
                            live target model + judge).
```

### Stage contracts

| Stage | Module | Class | Key method |
|---|---|---|---|
| M1 | `stages/probe.py` | `StrategyProbe` | `routed_slots(model, data) → set[str]` (what ranking composes over); `select(model, hints, data) → list[str]`; `detect_kind(model) → ModelKind` (display label) |
| M1 | `stages/probe_agent.py` | `ProbeAgent` | `probe(model, data, hint_failure_modes) → dict[str, Result]` |
| M1 | `stages/protocol.py` | `ExperimentProtocol` | `probe_hints() → list[str]` — maps NL description to failure-mode tags |
| M2 | `evalrx.analysis.analysis_module` | `AnalysisModule` | `analyze(results, model_name) → AnalysisReport` |
| M2 | `evalrx.analysis.stats_agent` | `StatsAnalysisAgent` | `analyze(results, model_name, protocol) → StatsAnalysisReport` |
| M3 | `stages/diagnosis.py` | `DiagnosisAgent` | `diagnose(report, prior_cycles) → DiagnosisResult` |
| M5 | `stages/surgery.py` | `SurgeryAgent` | `operate(hypothesis, model, results, data) → InterventionResult` |
| M4 | `stages/hypothesis_tester.py` | `HypothesisTester` | `test(hypotheses, report, data, protocol) → list[HypothesisTestResult]`; `stopping_criteria_met(results) → bool` |

**Pre-M1 (optional): `ProbeSearchAgent.run(model, seed_pool) → ProbeSearchResult`**
— a hierarchical Macro/Micro MCTS (`evalrx.analysis.probe_search.ProbeSearch`)
that synthesizes and evaluates new test cases (VLM QA in v1) rather than
analyzing an already-collected dataset; `result.failure_cases` is a `CaseBatch`
that can seed or extend the data M1 then probes. See
[m2_analysis.md#probe-search](m2_analysis.md#probe-search).

**M1 analyzer selection** happens in two tiers:

- **Tier (a)** `StrategyProbe` ranks analyzers by diagnostic value for the
  detected model kind, guided by the protocol description via an LLM judge:

  | Kind detected | Priority analyzers |
  |---|---|
  | VLM (image/video) | `pope`, `chair`, `attention`, `attention_rollout`, `attention_sink`, `prompt_contrast`, `mm_shap`, `logprob_entropy` |
  | Agent (`TOOL_CALLS`) | `loop_detect`, `ignored_obs`, `first_error_judge`, `counterfactual` |
  | LLM (text-only) | `attention`, `logit_lens`, `token_entropy`, `logprob_entropy`, `attention_sink`, `prompt_contrast`, `cka` |

- **Tier (b)** `ProbeGenerator` / `WhiteboxProbeGenerator` — when no standard
  analyzer covers the failure mode, an LLM or CLI agent writes a bespoke probe
  and runs it in a sandbox.

**M2 `StatsAnalysisAgent`** runs a catalog of statistical tools
(`signal_label_assoc`, `mcnemar_evalue`, `bootstrap_diff`, `friedman`,
`rank_corr`, `single_rate_evalue`) over the analyzer findings, applies e-BH
FDR correction, and produces a `StatsAnalysisReport` with a structured
evidence chain for M3. It can also be used standalone, outside the loop:

```python
from evalrx.analysis import StatsAnalysisAgent

rows = [
    {"case_id": "c0", "label": "fail", "low_img_attn": 1},
    {"case_id": "c1", "label": "pass", "low_img_attn": 0},
]

report = StatsAnalysisAgent().analyze_records(
    rows, id_col="case_id", label_col="label", signal_cols=["low_img_attn"],
)
print(report.conclusion)
print([r.summary for r in report.stats_results])
```

This is a different, confirmatory system from the standalone
`ExploratoryAnalysisAgent`/`HypothesisAgent` pair covered in
[Exploratory Analysis (M2/M3)](m2_analysis.md) — that one is purely
descriptive with no verdict; `StatsAnalysisAgent` is the loop's FDR-controlled
confirmatory stage.

**M4 `HypothesisTester`** asks two questions per hypothesis:

1. *Statistical support* — does the signal group fail at a significantly
   higher rate than the control group? Consumes M2's FDR-corrected stats when
   present; falls back to a clustered-bootstrap `stats.compare` call.
2. *Protocol consistency* — does the hypothesis match what the user
   described? Keyword-based by default; an optional `judge=` runs an LLM
   critic.

All stages are injectable:

```python
# VLDiagnoseLoop — ctx is a RunContext; see "RunContext" below for what it owns
ctx = RunContext(run_dir)
protocol = ExperimentProtocol(
    description="VLM suspected to ignore visual tokens ...",
    failure_patterns="spatial confusion, hallucinated objects",
)
loop = VLDiagnoseLoop(
    model=model,
    protocol=protocol,
    stats_agent=StatsAnalysisAgent(judge=model, figure_dir=str(ctx.figures_dir)),
    diagnosis_agent=DiagnosisAgent(judge=model),
    hypothesis_tester=HypothesisTester(judge=model, min_effect=0.05),
    surgery_agent=SurgeryAgent(judge=model, run_context=ctx),
    max_cycles=5,
    run_logger=ctx.logger,
)
report = loop.run(cases)
ctx.write_diagnose_report(report, cases)
fix = loop.run_m5(report, cases)   # M5 called post-loop on best hypothesis
```

### M5 SurgeryAgent — four strategies

M5 selects the first matching strategy:

1. **`verify_fn`** — caller-supplied callable; full custom override.
2. **`analyzer_params`** — re-run named analyzers with modified parameters; surface before/after findings.
3. **`ExperimentWriter`** (when `judge` is provided) — multi-phase LLM/CLI agent writes and executes a targeted Python diagnostic project:
   - Phase 1: Blueprint (YAML spec: file list, pseudocode, dependency order)
   - Phase 2: Sequential file generation with AST-based CodeMem context
   - Phase 3: Hard validation (AST parse; critical issues trigger repair)
   - Phase 4: Exec-fix loop (parse traceback → targeted single-file repair)
   - Phase 5: Tree search (optional; explore multiple candidates, score by metrics)
   - Phase 6: Review dialog (optional; coder-reviewer LLM exchange)
4. **Label correlation** — passive; correlate per-case signals with PASS/FAIL labels.

CLI coding agents (`codex`, `claude_code`, `opencode`, …) can substitute for the
LLM writer in Phase 1+2 via `ExperimentWriterConfig(cli_agent=CliAgentConfig(provider="codex"))`.
The generated code project is executed by `ExperimentSandbox.run_project()`.  Case images
are saved as JPEG files in the sandbox workdir so the agent can load them.

### Sandbox

`ExperimentSandbox` runs Python code safely in a subprocess.

```python
sandbox = ExperimentSandbox(workdir=Path("tmp/"))

# Single-file execution
result = sandbox.run("print('verdict: 1.0')")

# Multi-file project execution (M5 ExperimentWriter path)
result = sandbox.run_project(
    project_dir,
    entry_point="main.py",
    timeout_sec=60,
)
```

Key properties:
- **Path traversal protection**: `entry_point` is validated syntactically before copy and
  after copy (symlink-resolved) to prevent directory escape.
- **Harness injection**: `experiment_harness.py` is copied into every project directory before
  execution.  It provides time-budget management, metric reporting with NaN guards, and
  `results.json` persistence.  Projects cannot overwrite it.
- **Numbered project dirs**: concurrent calls produce `_project_1/`, `_project_2/`, etc. (thread-safe).
- **Cleanup policy**: project/script directories are deleted only on success (`rc==0` and
  not timed out), preserving failure artefacts for debugging.

`SandboxProtocol` is a structural type allowing transparent substitution of subprocess,
Docker, SSH, or other backends; `ExperimentSandbox` is the one implementation shipped.

### Persistent store — `JsonlStore`

`JsonlStore` is a durable implementation of the `Store` interface backed by three JSONL files
(`hypotheses.jsonl`, `results.jsonl`, `cases.jsonl`).  Hypotheses survive process restarts
and are fully reconstructed via `hypothesis_to_dict` / `hypothesis_from_dict`.

```python
store = JsonlStore(Path("runs/store"))
loop = VLDiagnoseLoop(model=model, protocol=protocol, store=store, ...)
```

### Analysis rules — VLM image-attention

`AnalysisModule` includes a VLM-specific derived metric for the `attention` analyzer.
Before applying threshold rules, it sums the attention weights of image-related tokens
(`<|image_pad|>`, `<|vision_start|>`, `<|vision_end|>`, …) from `top_attended_tokens`
and exposes `image_token_attention_ratio`.  A ratio below 0.05 fires a `medium`-severity
finding:

```
[MEDIUM] attention.image_token_attention_ratio=0.012 < 0.05:
VLM nearly ignores image tokens — attention dominated by text/structural tokens
```

This finding propagates to M3 DiagnosisAgent and M5 SurgeryAgent, closing the loop from
attention measurement to codex-generated diagnostic code.

### Result image overlays

A bare heatmap (`spatial_map`, `fail_mean_map`, …) carries no spatial reference
to the photo it was computed from, so neither a human nor a multimodal judge
can tell whether a highlighted patch corresponds to anything sensible.
`RelativeAttentionResult` (and any `Result` subclass that wants the same
treatment) exposes:

```python
result.overlay(key="spatial_map", alpha=0.6, cmap="jet")  # -> PIL.Image | None
result.save_overlay(key, path)                             # -> bool
result.image_overlays(fig_dir, stem_prefix)                 # -> list[Path]
```

`overlay()` alpha-blends the map onto its representative case image
(CAM-style, intensity-weighted so the background stays visible); it resolves
lazy `Inputs.image` paths/URLs the same way the model's forward pass did
(`transformers.image_utils.load_image`), so the overlay matches what was
actually fed to the model. `image_overlays()` is a duck-typed hook:
`RunLogger` calls it on any `Result` that defines it and saves the PNGs
into `M1/artifacts/` alongside the bare heatmaps, so overlays flow into the
same artifact list a multimodal judge already receives — no per-analyzer
wiring required.

### RunContext — single owner of a run's output directory

`RunContext` replaces the old per-example pattern of hand-written report
files, a logger buried under a `logs/` subdir, hand-built figure-dir paths,
and M5 sandboxes living in ephemeral temp dirs deleted on success.  One
`RunContext` owns the whole run root and hands every producer its
subdirectory, always through `RunLogger` (`evalrx/eval_agent/runlog/README.md`) —
there is no other logger to select:

```text
<root>/
├── run.json          run-wide events: run_start, cases, diagnose_reports, manifest, …
├── M1/log.json …     one JSON document per stage, plus each stage's own artifacts/
│   M5/log.json
├── contract/         one validated JSON per stage (see evalrx.contract), if emitted
├── artifacts/        M1 heavy numeric data (.npy / .json) written outside any stage
└── langfuse_trace.json
```

No `run_log.jsonl`, no persisted `prompts/`/`experiments/`/`tools/`/
`workspace/`/`fixes/` (generated text/code is captured inline into the
relevant stage's JSON instead), no `manifest.json`/`README.txt` (the manifest
lives inside `run.json`).

Each entry under a stage's array (e.g. `M3/log.json["diagnosis"]`) carries
`ts` (ISO-8601), a `schema_version` (int, bumped only when an existing
event's fields are renamed/removed/change meaning — additive fields don't
bump it, so a downstream parser can detect breaking changes without guessing
from `evalrx_version`), `event_seq` (a global sequence assigned under the
logger's lock — never derived from wall-clock order, so concurrent calls
stay correctly ordered), and stage-specific fields (findings, narrative, raw
LLM output, intervention status …). `run.json`'s `run_start` entry records
run provenance — `model`, `judge`, `git_commit` (falls back to the
`EVALRX_GIT_COMMIT` env var when the `git` CLI is unavailable, e.g. inside
the example Docker images), `data_fingerprint` (an order-independent hash of
the case batch, so two runs can be confirmed to use the same data) and
`label_distribution` (the base PASS/FAIL/UNKNOWN counts the diagnosis is
conditioned on). Nothing is externalized — `stats_results`, `findings`, and
every other per-event field are inlined verbatim in the stage's JSON document.
`evalrx/reporting/run_events.py`'s `read_run_events(root)` flattens `run.json`
+ every `M<n>/log.json` back into one ordered, flat event list (the same
shape every downstream reader — dynamic report, HTML export, dashboard,
Langfuse backfill — consumes), so most code never has to know about the
per-stage bucketing directly:

```python
from evalrx.reporting.run_events import read_run_events

events = read_run_events("run_dir")                          # run_dir or run_dir/logs
diagnoses = [e for e in events if e["event"] == "diagnosis"]  # all judge outputs
probes = [e for e in events if e["event"] == "probe"]          # M1 findings
```

or read one stage's document directly with any JSON tool:

```bash
jq '.diagnosis' run_dir/M3/log.json         # all M3 judge outputs
jq '.probe[-1].findings' run_dir/M1/log.json  # latest M1 findings
```

The event format is a **published JSON Schema** (Draft 2020-12), shipped as
package data at `evalrx/eval_agent/runlog/run_log.schema.json` and built from
`evalrx/eval_agent/runlog/schema.py` — so downstream parsers (in any language)
can validate an event instead of guessing field shapes. It's permissive by
design: it pins the common envelope (`event`, `schema_version`, `ts`,
`trace_id`, `stage`, `span_id`, `event_seq`), the per-event required fields
and core types, but allows additive fields (matching the `schema_version`
rule above).

```python
from evalrx.eval_agent import validate_event

validate_event(event)  # raises jsonschema.ValidationError on a violation
```

Set `EVALRX_VALIDATE_LOG=1` to have `RunLogger` self-check every event it
writes against the schema and warn (never raise) on a violation — a CI/dev aid
to catch a producer drifting from the contract. Both paths need the optional
`jsonschema` dependency (`pip install evalrx[dev]`).

```python
from evalrx.eval_agent import RunContext, VLDiagnoseLoop

with RunContext("examples/foo/outputs", verbose=True) as ctx:
    stats_agent = StatsAnalysisAgent(judge=judge, figure_dir=str(ctx.figures_dir))
    loop = VLDiagnoseLoop(..., run_logger=ctx.logger)
    report = loop.run(cases)
    ctx.write_diagnose_report(report, cases, discovery=discovery_rows)
# run.json/M*/log.json are flushed incrementally throughout the run;
# finalize() (called on exit) just closes them out and inlines the runtime tree.
```

`write_diagnose_report(report, cases, discovery=...)` writes the standard
`report/` deliverables from an `AutoDiagnoseReport` (both loops return
this one class — see "Stage contracts" above), replacing the
`_write_report_artifacts` boilerplate previously copy-pasted into every
example.

**Per-trial folders** (`ctx.new_trial("fixes" | "experiments", label)`):
each fix candidate or M5 experiment gets its own numbered folder —
`fixes/03_widen_crop/` — holding the generated code, the sandbox it ran in,
judge prompt/output, `record.md`, and `result.json`, instead of scattering
those across `tools/` / `workspace/` / `fixes/` and re-correlating them by
filename slug.  A `Trial`'s folder (and its `workspace/`) is created lazily
on first write, so a candidate discarded before producing anything (e.g. a
deduped proposal) leaves no empty folder — a gap in the numbering honestly
means "proposed, then discarded," not a missing record.  `ctx.new_workdir(label)`
is the non-trial equivalent for sandboxes that don't belong to a numbered
attempt (e.g. M1/M2 tool codegen). There are no persisted trial
folders — a trial's generated code/output is inlined into its stage's
JSON, and the sandbox it ran in lives under an ephemeral `ctx.runtime_root`
tempdir that's deleted at `finalize()`, not `fixes/`/`experiments/`.

### FixAgent — tiered post-loop repair (M5)

`FixAgent` (`stages/fix/agent.py`) is a second M5 path, invoked via
`loop.run_fix(report, data)` after `loop.run()` — distinct from `SurgeryAgent`
above, which verifies *why* something fails; `FixAgent` proposes and validates
candidate *fixes*. The allowed intervention space is an **input** (`FixTier`,
default `L2_SCAFFOLD`); there is no automatic escalation.

`FixAgent` itself only orchestrates: `FixProposer` builds candidates,
`PipelineCoder` handles agent-written pipelines, `CandidateValidator` measures
the baseline and runs each candidate kind, `fix.verdict` turns validations
into verdicts and recommendations, and `FixRecorder` logs. Each piece of
per-run state has one owner; the agent passes the tier window, the decode
floor and the `Baseline` explicitly. A conditional built-in repair is one
entry in `CONDITIONAL_DEFAULTS`; a spec for the floor or a pre-registered
allowlist is one entry in `BUILTIN_SPECS` (the judge-less fallback list in
`FixProposer._l2_candidates` is still separate). Give either a reader-facing
sentence in `BUILTIN_DESCRIPTIONS`. A new candidate kind is one execution
method on `CandidateValidator` plus its entry in the kind map.

The validator asks the model in batches. The fresh baseline samples are one
`try_generate_batch`, drawn once for a model and a set of cases and shared by
every tier of the search; a template candidate is one; a spec (`run_pipelines`) runs
every case and every sample of its strategy as probes, one round of generation
per strategy step. A coded pipeline runs in a sandbox and reaches the model
through a bridge: one host thread answers the calls that arrive together as one
batch, so the coder is told to run one thread per case. Candidates that call a
method on the model itself (registered repairs, visual search, internals, weight
edits) run one case at a time, because they hook the model while it generates.


```text
L1   input space        prompt rewrites, instruction strategies
L2   scaffold space     agent-designed pipelines around the unchanged model
                         (multi-call, external tools, aggregation) — sandboxed,
                         bridged model access; labels never reach the code
L3a  internals (read)   read attention/logits to guide scaffold actions
L3b  internals (write)  modify the forward pass (attention reweighting,
                         sink suppression, activation steering)
L4   parameter space    fine-tune recipe — v1 executes LoRA on the language
                         model, trained on a caller-supplied diagnosis-only
                         pool; other recipe shapes (sft/full, vision_encoder/
                         projector) are recorded, not yet executed
```

Every candidate is validated against the unmodified baseline with paired
McNemar + e-value (never a bare p-value); a *fixed* verdict means the
candidate repairs significantly more cases than it breaks.  `max_repair_rounds`
(default 1) lets the judge/coder retry with *different* strategies within the
same tier after a round where nothing validates — never re-proposing an
identical candidate (`FixAgent._signature`), never raising the tier itself.
`loop.run_fix(..., auto_escalate=True)` steps the ceiling tier L2 → L3a → L3b
automatically, feeding each round the full history of prior failures.  When no
candidate validates, the outcome carries a `recommendation` (e.g. "raise to
L3a") for the caller to act on. Each candidate's code/sandbox/record lives
under its own `fixes/NN_label/` folder when a `RunContext` is attached (see
above).

## Public Surface Guidance

The intended stable public entry points are:

```python
# Model construction — two paths, same result object
evalrx.wrap(model, tokenizer, *, want=(), **runtime)  # bring your own model
evalrx.load(key, *, backend, want, checkpoint, **runtime)  # curated checkpoints

# Config-driven run
evalrx.run(config, data)
evalrx.load_config(path)

# Registry / discovery
evalrx.list_specs()
evalrx.get_spec(key)
evalrx.registry

# Core types
evalrx.Capability
evalrx.FailureCase
evalrx.Result

# Diagnosis stages and logging
from evalrx.eval_agent import DiagnosisAgent, RunLogger, StrategyProbe, SurgeryAgent

# Protocol-guided diagnosis — VLDiagnoseLoop (M1→M2→M3→M4, M5 post-loop)
from evalrx.eval_agent import (
    VLDiagnoseLoop, ExperimentProtocol,
    StatsAnalysisAgent, HypothesisTester,
)

# Run output ownership + post-loop tiered repair
from evalrx.eval_agent import RunContext, FixAgent, FixTier
```

Lower-level implementation details (`compose`, `HFLocalModel`, `infer_spec`,
`Backend`, `ModelSpec`) should remain under their package namespaces unless they
are meant to become long-term extension APIs.
