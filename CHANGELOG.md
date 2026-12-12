# Changelog

All notable changes to EvalRX will be documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed — `patchscope` asks its decoding forwards for no cache and one position's logits

`patchscope` reads a state by a forward of the short target prompt (21 tokens for the default)
and looks at the placeholder, its last position, only. On Qwen3.6-35B-A3B (weights 65 GB on
an 80 GB card) a CharXiv case took 6.3 to 9.3 GB above the weights, and a scored triage run
lost 48 of its 64 sample cases: one chunk ran out of memory where the media rows were joined
(a 2.5 GB block with 69 GB allocated and 7.9 GB reserved in fragments), and the step is
blocked after a failed chunk. Where the memory went, measured on those 64 cases:

- 5.1 GB was one decoding forward of 64 rows, the same for every case. 4.0 GB of it was the
  cache a model returns by default: the recurrent states of the 30 linear-attention layers,
  2.1 MB a row and layer, which `patchscope` never reads. The forwards now pass
  `use_cache=False`: 1.3 GB a forward, the placeholder's logits the same bit for bit.
- `logits_to_keep=1` where the model's forward has the argument: the logits of 64 rows are
  0.03 GB, not 0.62 GB.
- A media token is read for its top token, and its row of the vocabulary (1 MB) was kept
  until the last batch and then joined with the others: 2.8 GB for a picture of 1,024 tokens
  at three layers, twice at the join. Each batch is now reduced to its top tokens.
- The last row of the case's own logits is a copy; as a view it kept every position's
  (0.5 GB at 1,141 tokens).

On the 64 cases, one at a time, the unchanged against the changed analyzer: the peak above
the weights goes from 6.3 / 8.1 / 9.3 GB (least / median / most) to 1.5 / 1.6 / 2.6 GB, and
the most is now the case's own forward (the vision tower at 1,024 image tokens). Every
reading is the same: 924 row readings, 2,560 curve points and as many top tokens, 124,032
media words, and the patch check is 0.0 both ways. The changed analyzer on all 64 in one
call writes the same rows and peaks 2.8 GB above the weights. The time is the same (931 s
and 890 s). On the tiny models of the test suite (nine families) the output is unchanged
too.

### Changed — `gradcam` keeps the autograd graph from its layer up, not from the first layer

A loaded model's weights all require grad, so the gradient pass recorded every layer,
and `gradcam` reads one. On Qwen3.6-35B-A3B (40 layers, layer 20 read, weights 65 GB on
an 80 GB card) that was 18 MB a prompt token: CharXiv prompts from about 690 tokens on
were skipped as `out_of_memory`, 9 of 16 cases in one triage run and 34 of 54 in another.

- `_internals.access.weights_as_constants(model)`: no weight requires grad inside the
  block, and every flag is put back on exit, also on an error. `gradcam` runs its forward
  in it, so the state its hook records is a leaf and the layers below run as under
  `no_grad`. Measured on the 16 cases: 7.7 MB a token (43%), all 16 fit (the longest,
  1,017 tokens, peaks 8.2 GB above the weights), and on the 7 that fit both ways the
  gradient is the same element by element; the margins are the same on all 16. The
  changed analyzer on the 54 cases the second triage run planned: all 54 measured (peaks
  1.9 to 9.3 GB above the weights), and the 20 rows the unchanged analyzer had written
  are the same in every reading.
- Not on a stack whose layers read side state (Inkling 2's block states and messages):
  the state entering a block's first layer is handed on as side state too, and a leaf
  loses that part of the gradient. On the tiny loop stack the gradient differs at every
  execution of such a layer (5 of the 10) and at no other, and the default layer is one
  of them. On these stacks the pass keeps the whole graph as before, and the readings are
  unchanged.
- `generic_attention` and `attribution_patching` are unchanged: they differentiate
  towards tensors that require grad because the weights do.

### Changed — exploration leaves `Sk` and `Sw` on route S (`score-8`)

The scored scheduler's exploration takes the representative of every other route's layer
to each active route. With the routing layers that included `expert_knockout` and
`routing_patching`, which were placed on route S alone because their readings are drops
of the answer margin, and the FAIL cases of another route have less margin to lose. On
Qwen3.6-35B-A3B / CharXiv the first decision of a scored run was `routing_patching` on
the unstable errors (one chunk, never completed): their clean margin was 2.0 logits
against 3.9 for their controls (4 and 8 cases).

- `Layer.own_route_only`: exploration never takes the layer's candidate to another
  route. Set on `Sk` and `Sw`. `Sr` (`router_usage`) only reads, and is still explored on
  the other routes.
- The rules, the value of a candidate and a run on a model without `ROUTING` are
  unchanged; `RULES_VERSION` stays `rules-7`. The scoring version is `score-8`.

### Changed — The held-out M4 pass on the judge route has no probe-call time budget

- `JudgePolicy` runs the held-out pass with `ProbeAgent.time_budget_sec` off (it was
  1800 s times the number of analyzers in the largest group) and puts the budget back
  afterwards. The budget bounds a probe call whose cost is not known yet; the pass
  re-runs analyzers that already ran on the explore cases with the same arguments,
  and one skipped for time left its hypotheses unmeasured (`"partial"`) after the
  other analyzers had been paid for. On Qwen3.6-35B-A3B / CharXiv `expert_knockout`
  took 3587.5 s on 256 held-out cases against 3600 s, with `routing_patching` still
  to start. A pass can still be `"partial"` when an analyzer fails or a signal has no
  result. The fixed route and `run_confirm` keep the call budget.

### Changed — The held-out M4 pass keeps one record of what it could not measure

- `m4_holdout_detail["unmeasured"]` maps a hypothesis id to the reason its signal has
  no held-out result (`"expert_knockout gave no result (not run: the 3600s M1 time
  budget was spent)"`, or `"<signal> has no result on the held-out cases"`), and the
  pass is `"partial"` exactly when it is not empty. It replaces the per-analyzer
  `not_rerun`, the per-result `evidence["not_rerun"]` and the id-to-signal form of
  `unmeasured`; `summary.json` has `m4_holdout_unmeasured` and no longer
  `m4_holdout_not_rerun`. An analyzer that gave no result and that no hypothesis's
  test reads no longer makes the pass `"partial"`.
- `StatsAnalysisAgent.analyze(required_signals=...)` (`plan_stats_input(required=...)`):
  per-case signals that are tested whatever their rank under `max_signal_tools` and
  whatever tools the judge selects. The held-out pass passes the signals its
  hypotheses name, in place of raising the agent's cap for the call. A hypothesis
  with no `test_signal` (routed on its design text) is under the cap, as on the
  explore split.
- `benchmark/runner.py`: `_arch_state` and `_arch_facts` read the pass count through
  one helper, and the routers are found with `_internals.routing.module_at` (was
  `_resolve`).
- The held-out tests share `tests/test_eval_agent/holdout_support.py`.

### Fixed — The held-out M4 pass re-measures a signal a later M2 report left out

In a judge-driven run on TML-d24-varloop / CharXiv (tag `m14f`) the first M2 report,
over `loop_contrast` and `pass_lens`, tested `pass_lens.pl_top1_flip_rate`, and a
hypothesis was supported on it. The second report, over four analyzers, left that
signal out: M2 tests its highest-ranked signals up to a cap (16 in a benchmark run).
The held-out pass read the analyzers to re-run from the run's last report, so it did
not re-run `pass_lens`; the hypothesis came back `test_signal_unmet`, and the pass
was reported `"confirmed"` with nothing missing.

- The judge's tools record the M2 report each hypothesis was proposed from or tested
  on (`RunState.tested_on`), and `holdout_groups` asks that report which analyzers
  the hypothesis's test read; the run's last report is asked only when that one names
  none.
- The M2 of the held-out pass always tests the signals the hypotheses name
  (`required_signals`, first entry above). The correction family is unchanged (the
  results the hypotheses' tests read).
- A hypothesis tested on a measured signal on the explore split that has no result
  for it on the held-out split makes the pass `"partial"`:
  `m4_holdout_detail["unmeasured"]` and `summary.json` `m4_holdout_unmeasured` map
  the hypothesis id to the reason.

Replaying `m14f`'s logs, the held-out pass now names `pass_lens`, `causal_trace` and
`loop_contrast` (before: `causal_trace` and `loop_contrast`).

`Stages.test_on_holdout` is one implementation for both ways of calling it: a call
without `groups` (the fixed route, `run_confirm`) is one group whose analyzers run as
the probe agent last ran them. Those callers' held-out M2 therefore also tests the
signals the hypotheses name; their results and `m4_holdout_detail` are otherwise
as before (`runs` and `evidence["analyzer_params"]` are set only when the caller gave
the arguments). `Stages.analyze` no longer takes `family_of`, `Stages.test_hypotheses`
no longer takes `not_rerun`, and `correct_over_designated(tester, parts)` takes
`[(hypotheses, report)]`.

### Changed — The held-out M4 pass runs an analyzer once for each set of arguments a hypothesis read

In a judge-driven run on TML-d24-varloop / CharXiv the judge called `pass_lens` with
`target="prediction"`, tested a hypothesis on it, then called it with `target="gold"`
and tested two more. The held-out pass re-ran `pass_lens` once, with the arguments of
the last call. The first hypothesis's signal happened not to depend on the target; had
it, the hypothesis would have been tested on a measurement it was not stated about,
under the same signal name.

The judge's tools now record the arguments each analyzer was called with and, per
hypothesis, the arguments behind the M2 report it was tested on
(`RunState.probe_params` / `stats_params` / `tested_on`). `holdout_groups`
puts hypotheses that need an analyzer under different arguments into different groups,
and `Stages.test_on_holdout(..., groups=...)` runs each distinct (analyzer, arguments)
pair once, runs M2 once per group and tests each group's hypotheses on their own
report. An analyzer the groups share is not repeated. The multiplicity correction is
still one family, the results the hypotheses' tests read, over all groups
(`correct_over_designated`). Each held-out result carries
`evidence["analyzer_params"]`, and `m4_holdout_detail["runs"]` lists the runs. A run
in which no analyzer was called twice differently has one group and one pass, as
before; its analyzers now get the recorded arguments explicitly, where the pass used
to replay those of each analyzer's last call. A run that did not answer leaves only
its own hypotheses unmeasured (`partial`, with the arguments in the reason).

One M2 report per group goes to the run log (`M2/log.json`, cycle -1); the contract
payload `c-1.m2.json` holds the first group's, `c-1.m4.json` every hypothesis's result.
The fixed order and `run_confirm` pass no groups and are unchanged.

### Changed — Target-model calls are written to `M1/log.json` on a timer, not one write per call

`RunLogger.log_model_call` rewrote the whole `M1/log.json` for every call. An analyzer
makes thousands of calls and the document grows with each, so a probe took longer the
later it ran: on TML-d24-varloop / CharXiv a 256-case `pass_lens` took 1594 s as the
first probe of a run and 4851 s in the held-out pass of the same run, with about the
same time in the model (973 s and 1116 s). By then the document was 120 MB and one
write of it took about 2 s. The held-out pass ran out of its time budget on this in
both full runs, before it reached its second analyzer.

A model call is now written at most every 30 s (`MODEL_CALL_FLUSH_SEC`;
`RunLogger(model_call_flush_sec=...)`, `0` restores one write per call), and further
apart when a write itself takes more than 3 s, so that about a tenth of the time at
most goes into writing. The calls are in memory at once and reach the disk with the
next write of the document: the timer, any other M1 event (the probe entry that closes
an analyzers' run), `close()`, or interpreter exit for a run that ends on an exception.
Every other event is written when it is logged, as before. Replaying the 8728 model
calls of that run through the logger gives 231 writes of the document, 152 s in all.
What changes for a reader:
a process that is killed loses the model calls of its last interval, and a viewer that
follows a running probe sees its calls up to that much later.

### Changed — The held-out M4 pass corrects over the signals the hypotheses name, and reports `partial` when an analyzer gave no result

Two things the judge-driven runs on TML-d24-varloop showed about the held-out pass
(`Stages.test_on_holdout`, both the fixed order and `JudgePolicy(confirm_on_holdout=True)`).

- **Correction family.** M2 corrects over every result it computes, so on the held-out
  split the family was every signal of the re-run analyzers: on babyvision_choice, 21
  results for 8 hypotheses that named 6 of them. The hypotheses are fixed before that
  split is touched and each names what decides it, so the pass now corrects over the
  results their tests read (`correct_over_designated`,
  `HypothesisTester.designated_results`). `corrected_rejections` of the held-out M2 report
  describes that family (`family: "designated"`, `n_tested`, `n_results`) and keeps the
  all-results correction under `all_results`; a result outside the family keeps its
  all-results verdict. On the split the hypotheses are mined from, the correction is over
  every result as before. A hypothesis without `test_signal` is routed on its test text, and
  the results that routing reaches are its share of the family.
- **`partial`.** On charxiv_rq the pass ran out of time before `expert_knockout`; four
  hypotheses had no value for their signal on the held-out cases and the run reported
  `m4_holdout: "confirmed"`. The status is now `"partial"` when a pinned analyzer gave no
  result there (out of time, failed, or filtered). `AutoDiagnoseReport.m4_holdout_detail`
  holds the analyzers pinned, the ones without a result with the reason (`not_rerun`) and
  the size of the family; `summary.json` gains `m4_holdout_not_rerun`, the diagnose report
  in `run.json` gains `m4_holdout` and `m4_holdout_detail`, and the verdict of a hypothesis
  left without its signal says so (`evidence["not_rerun"]`): unmeasured on the held-out
  cases, not unreplicated. (These three records are one now, `unmeasured` by hypothesis:
  first entry above.)

### Changed — M4 judges on the one signal a hypothesis names, the critic's ruling counts, and a `--skip-fix` run ends on held-out cases

A judge-driven M1..M4 run on TML-d24-varloop / CharXiv closed as resolved with three
supported hypotheses; read against its own logs, one verdict rested on a word, the M3
critic had rejected all three supported claims as confounded, and every test was on the
cases the hypotheses were mined from.

- **`test_signal`.** M4 routed on every identifier in a hypothesis's test text and took
  the largest effect among the results, so a signal cited as a subgroup filter decided a
  hypothesis about another one; a test text with no identifier was matched by single
  words, and "Next cycle, ..." routed a self-correction hypothesis to
  `expert_knockout.ek_next_text`, which refuted it. M3 now gives each hypothesis a
  `test_signal`: the one measured signal or strategy contrast that decides it, or
  `"none"`. `HypothesisTester` judges on that entry alone (`routed_by="test_signal"`),
  records `"none"` as not testable this cycle (`"no_test_signal"`) and a name without a
  result as unmet (`"test_signal_unmet"`); a name without a result is sent back to the
  judge once. `Hypothesis.test_signal` is `None` when not stated (a judge that leaves the
  field out, a stored hypothesis), and such a hypothesis is routed on its test text as
  before, single-word matching included. The direction a verdict prints is the registered
  `expected_association`, where it used to be re-read from the text and could contradict
  the verdict beside it.
- **Contested.** M4 tests whether the named signal differs between failing and passing
  cases; whether that shows the claimed mechanism is what the M3 critic rules on, and M4
  ignored the ruling. `HypothesisTestResult.contested` is true for a supported result
  whose hypothesis the critic rejected. Its status and statistics are unchanged; it is
  left out of `best_hypotheses` and `stopping_criteria_met`, so `resolved` and
  `verified_hypotheses` no longer count it, the judge's board marks it with the critic's
  reason, and `stop(resolved=true)` on it alone is refused. It stays a lead for M5 and the
  fix stage.
- **Held-out pass.** `JudgePolicy(confirm_on_holdout=True)` adds one M4 pass after the
  judge stops (`Stages.test_on_holdout`, until now used by the fixed order only): the
  analyzers the hypotheses' tests read are run on the confirm split with the arguments the
  judge called them with, and every hypothesis is tested once more. Those verdicts become
  the report's; the explore ones are kept in `AutoDiagnoseReport.explore_test_results` and
  as `explore_status` in each result's evidence. The benchmark runner turns it on with
  `--skip-fix`, where nothing else reads CONFIRM (`--confirm-hypotheses` /
  `--no-confirm-hypotheses`; `summary.json` gains `m4_holdout` and `n_contested`). A run
  that repairs is unchanged: CONFIRM stays unread until the frozen candidate.

### Fixed — M1 analyzers grade with the task's scorer on the judge route

The analyzers that grade an answer themselves (`loop_contrast`, `prompt_contrast`,
`modality_ablation` through `score_fn`; `coverage_verification_gap`, `self_repair`,
`cot_faithfulness`, `knowledge_reasoning_split`, `step_rollout_value` through `grader`)
were built with constructor defaults on the judge route, and their default reading of
`case.expected` is looser than the scorer that sets the PASS / FAIL labels: a gold that
appears anywhere in the output counts (gold `E2`, output `E1, E2`). On the 1,000 CharXiv
baseline outputs of TML-d24-varloop the two disagreed on 56 (52 FAIL outputs read as
correct, 4 PASS outputs as wrong); `loop_contrast` then reported 66 of 120 cases correct
at the run's own pass count where the labels said 60, and the judge took the difference
for unstable labels. The triage route already passed the task's scorer to the three
`score_fn` analyzers.

`runner._m1_analyzer_overrides` now builds all eight with `tasks.score_case` (and
`modality_ablation` with `tasks.answer_key` on a reason-first task, as the triage route
does), on every backend and for the pinned and the judge selection alike; the re-sampling
analyzers keep their sampling settings beside it. A test fails when a registered analyzer
with a `score_fn` / `grader` it can be built without is missing from the two tables.

### Added — the judge-driven diagnosis sees a looped or routed model's own probes

A first judge-driven run on a looped mixture-of-experts model (TML-d24-varloop, CharXiv)
went through M1 to M4 without one loop or routing probe: the judge was never shown them
and was never told what the model is. Three changes, none of which alters a run on a
plain dense model.

- **Ranking.** `StrategyProbe.select` ranked by the batch's modalities and left every
  other compatible analyzer to an alphabetical tail, so `loop_contrast`, `pass_lens`,
  `pass_patching`, `router_usage`, `expert_knockout` and `routing_patching` sat past the
  12 probes `list_probes` shows. `_ARCH_PRIORITY` lists them per capability
  (`LOOP_PASSES`, `ROUTING`) and `select` alternates them with the modality ranking from
  the second place on, one of each capability in turn; a pinned list
  (`priority_override`) is not widened. New failure-mode tags route M3 hypotheses to
  them: `unsettled_iteration`, `over_iteration`, `expert_misrouting`,
  `expert_dependence`, `media_misrouting` (listed in the M3 prompt).
- **Protocol.** `runner.with_architecture` appends what the loaded model is to the
  protocol's description and puts the same facts under `metadata["architecture"]`: the
  looped block's layers, the pass count of the run and the counts offered, the layer
  executions of one forward, the routers' layers, experts and top-k. Counts are read off
  the live module; a served model gets what its spec says.
- **Availability.** The catalog listed a probe as runnable when the model had its
  capabilities. The Inkling 2 loop specs have attention maps and no editable attention,
  so `attention_knockout`, `attention_sensitivity`, `attention_temperature` and
  `generic_attention` were listed, chosen, and refused at their first case. The model
  side of the triage's `gate` is now `triage.executor.model_gap`, and
  `probing.pre_run_gap` asks it for `availability`, the router's listing and the probe
  agent's own selection (`_offerable`). It refuses on what it finds in the model's
  modules, so a scripted or served model's listing is unchanged.

### Added — triage layers for `expert_knockout` and `routing_patching` (`rules-7`)

The two analyzers that rewrite a mixture-of-experts model's routing were run by hand so
far. They are now the candidates of two layers that follow `Sr` at the end of route S, on
a model with `ROUTING` (`rules.layers_for`); neither is part of `LAYERS`.

- `Sk` runs `expert_knockout(target="prediction")`. Carded readings: `ek_off_last`,
  `ek_off_media`, `ek_off_text` (logits of the answer margin lost with the chosen experts
  off), `ek_specificity_last`, `ek_specificity_media`, `ek_specificity_text` (the margin
  lost with the next-best experts as a share of that) and `ek_next_flips`.
- `Sw` runs `routing_patching(target="prediction")` on cases with media. Carded readings:
  `rp_media_effect`, `rp_overlap_media`, `rp_carry_all`, `rp_carry_media`,
  `rp_restore_all`, `rp_restore_media`. Where no planned case has media the gate reports
  it `unsupported` and nothing is spent.
- Each step's own check (every router's own choice written back gives the run's logits) is
  its fidelity verdict. Both read the first generated token, so they are not applicable
  where outputs reason before they answer. Where the routing cannot be rewritten (a router
  that leaves the choice to its layer: Qwen3-MoE on transformers 4) the gate reports them
  `unsupported`; `Sr` still runs there.
- The drops are in logits of the answer margin, so cases with a smaller margin have less to
  lose. The cards say so and carry the shares beside the drops; the margin itself is not
  carded.
- Which models: every `hf_local` spec with `is_moe` and a router path gets the two layers
  (the Qwen3-MoE and Qwen3.5-MoE families, the Inkling 2 loop specs, `deepseek-v3`); a
  text-only one runs `Sk` alone. Run on real weights so far: Qwen3.6-35B-A3B and
  TML-d24-varloop-research. Any other model keeps its layers.
- What to expect: on the one dataset where the two were measured at scale (Qwen3.6-35B-A3B,
  CharXiv reasoning questions answered directly, 1,000 cases) their readings did not tell
  FAIL from PASS beyond what the first-token margin already does.
- `RULES_VERSION` is `rules-7`: a report of `rules-6` is refused by the validation, as
  after every change of the rules.

### Fixed — `send_to_next` names the experts the router ranks below its choice, in the order it picks in

- `send_to_next` (the `next` rewrite of `expert_knockout`) took the next `top_k` experts by the
  scores a router returns. A router with a per-expert correction (`e_score_correction_bias`:
  Inkling 2 loop, DeepSeek-V3) picks by its scoring function of the scores plus the
  correction, so on such a model the tokens were sent to other experts than the ones just
  below the choice. It now ranks by `pick_order(router, scores)`, and `RouterCall` carries
  the router module.
- The rebuilt order is checked at every edited row: the router's own choice has to be its
  `top_k` (ties apart), otherwise the edit raises. A router that restricts its pick further
  (DeepSeek-V3 picks within the best groups of experts) is refused there instead of being
  given wrong experts.
- What changes: `ek_next_*`, `ek_specificity_*` and `ek_next_flips` on models whose router
  has a correction. Routers that pick by a softmax of their scores (Qwen3-MoE, Qwen3.5-MoE)
  get the same experts as before; `off` readings, `routing_patching` and `router_usage` do
  not use the order.
- Measured on real weights. TML-d24-varloop-research (ChartQA, 3 passes, 26 FAIL + 26 PASS;
  largest correction 0.98): against a second implementation with its own hooks the `next`
  readings disagreed in 467 band values (three bands) and 156 (one band) before and in
  none after (3,074 checks over both runs, largest difference 9.5e-5); the two rules name sets of experts that overlap 0.49
  (Jaccard). The readings moved little: mean `ek_next_last` 3.33 to 3.36, `ek_next_media`
  0.41 to 0.38, `ek_next_text` 1.50 to 1.47, and the answer still changes under some `next`
  rewrite in all 52 cases. Qwen3.6-35B-A3B (CharXiv, 4 cases): every reading equal to the
  one before.
- The tiny Inkling 2 loop model of the tests has a correction of zero, which is why the
  tests did not see this; the new test sets one.

### Added — vision reasoning datasets: `charxiv_rq`, `babyvision_choice`, `babyvision_blank`

- `charxiv_rq`: the reasoning question of each of the 1,000 charts of the CharXiv validation
  split, with the benchmark's answer instruction for the question's answer type.
- `babyvision_choice` (135 questions, 2 to 6 options) and `babyvision_blank` (253 fill-in
  questions): BabyVision, split by answer kind because a task has one. The data is the archive
  of the benchmark's GitHub repository at a fixed commit, checked against its SHA-256.
- Task kind `item_sequence` for answers that are a short sequence of items (a grid position, a
  list, a set of pairings): `(4,7)` = `Row 4 Column 7`, pairings in any order, every other
  list in the gold's order. `exact_or_numeric` reads `(1,12)` and `(11,2)` as the number 112.
- Each manifest holds the whole dataset in a seeded order; `--limit N` is a seeded sample.
- All three ask for the answer alone and are scored by rule. Both benchmarks have a model
  judge every answer, so accuracies here are lower than published ones and not comparable.
- Measured with Qwen3.6-35B-A3B (direct answers, greedy, thinking off, eager attention, one
  80 GB GPU): `charxiv_rq` 533 of 1,000; `babyvision_choice` 58 of 135 (a uniform guess gets
  29%); `babyvision_blank` 27 of 238, the other 15 (the largest images) ran out of memory.
- The request for the answer alone had to rule out an explanation: after "Answer with only
  the final answer." 269 of the 1,000 CharXiv outputs, 52 of the 135 BabyVision choice outputs
  and 37 of the 238 fill-in outputs were reasoning cut at the token cap.

### Added — routing writes for mixture-of-experts models: `expert_knockout`, `routing_patching`

`router_usage` reads where a mixture-of-experts decoder sends its tokens. These two change
it and read the answer again. Neither is a triage layer yet.

- `_internals/routing.py`, the write side: `routing_override(model, {step: edit})` rewrites
  what a router hands its layer (the experts, and the factor each one's output is multiplied
  by) at chosen execution steps and token rows; everything after is recomputed. Edits:
  `switch_off` (the chosen experts of these tokens contribute nothing), `send_to_next` (the
  tokens go to the experts ranked just below the choice, with the same factors),
  `force_rows` (the rows get another run's routing, from `routing_capture(..., raw=True)`)
  and `keep_rows` (the own choice written back, the check). Every written choice is checked
  against the tensors the layer's experts are called with (`OverrideSession.verify`).
  It needs a layer that takes its router's choice as returned, as the transformers 5 blocks
  of Qwen3-MoE, Qwen3.5-MoE and the Inkling 2 loop do (the three it was run on; the
  Qwen4-Exp block has the same `gate` / `experts` calls in its source and was not run).
  A bare linear router whose layer picks the experts itself (Qwen3-MoE on
  transformers 4) is refused before any forward (`routing_write_gap`, and through
  `Analyzer.config_gap` a host reports the two analyzers as not runnable there).
- `expert_knockout` (`ROUTING` + `LOGITS`): for the answer position, the media tokens and the
  other prompt tokens, in `n_bands` consecutive bands of the routed layer executions
  (default 3), the chosen experts are switched off or the tokens sent to the next-best ones.
  Per case: the margin lost either way (`ek_off_*`, `ek_next_*`), their ratio where the first
  is at least `min_effect` (`ek_specificity_*`: how much depends on the router's exact
  choice) and whether a re-route changes the first token (`ek_next_flips`). 2 + 2 x groups x
  bands forwards per case.
- `routing_patching` (`ROUTING` + `HIDDEN_STATES` + `LOGITS`, cases with media): the media
  tokens are corrupted as in `causal_trace` (noise or a gray image); the corrupted run's
  routing is written into the clean run (`rp_carry_*`: the share of the lost margin the
  choices alone cost) and the clean run's into the corrupted one (`rp_restore_*`: the share
  they alone bring back), for all positions, the media tokens, the other prompt tokens and
  the answer position. `rp_overlap_*`: how many of a token's experts the two runs share.
  3 forwards per case, 8 more where the corruption moves the margin by `min_effect`.
- Both run on a looped stack (an edit names one execution of a looped layer) and check
  themselves on every case: each router's own choice written back must give the run's
  logits.
- `_internals` changed, so every analyzer's tool version changed: a resumed triage measures
  again instead of reading an older ledger back.
- Run on Qwen3.6-35B-A3B (`qwen3.6-35b-a3b-vl`, bf16, one 80 GB card, transformers 5.24.1)
  on 18 ChartQA cases (9 FAIL, 9 PASS): the own choice written back gave the run's logits
  exactly on every case (max difference 0.0); on the first case, all experts off at every
  position moved the last-position logits by up to 19.5; `expert_knockout` took 205 s (20 forwards per case),
  `routing_patching` 171 s with 16 of 18 cases traceable; peak memory 68.0 GB. With noise on
  the image tokens those tokens keep 8% of their experts (chance 1.7%), the other prompt
  tokens 62%. The per-case shares are wide at this sample size (margins of 0.25 to 5.5
  logits on bf16 logits), so the run checks the mechanism and supports no FAIL / PASS claim.
- Tests (`tests/test_analyzers/test_routing_writes.py`, tiny Qwen3-MoE, Qwen3.5-MoE and
  Inkling 2 loop): experts switched off against hooks that take the routed part out of the
  block's output by hand; the next-best experts against the scores; forced rows against the
  donor; one execution of a looped layer; a written choice that does not reach the experts;
  the analyzers' readings against a recomputation; routers with zero weights carry nothing.

### Added — specs for Qwen3.6-35B-A3B (`qwen3.6-35b-a3b`, `qwen3.6-35b-a3b-vl`)

The first mixture-of-experts model without a loop that the routing read was run on with
real weights. `model_type` `qwen3_5_moe`: the Qwen3.5 hybrid stack (30 linear-attention and
10 full-attention layers) with 256 experts in every layer, 8 per token, and a shared expert
every token passes. As for Qwen3.5 the checkpoint has two specs: the text spec loads the
language tower alone, `-vl` adds the vision tower. Both locate the router (`mlp.gate`), so
an `hf_local` handle has `ROUTING` and a triage of either gets the `Sr` layer.

- Checked on the checkpoint with transformers 5.24.1 (bf16, eager, one 80 GB card): 65.4 GB
  after the load with the vision tower and 64.6 GB without; a forward returns 10 attention
  maps, 41 hidden states and 40 routed steps; the two specs give the same next-token
  distribution on a text prompt. A full triage of the `-vl` spec ran on that card (ChartQA,
  96 cases, 16 minutes including the load): the attention tap and the patchscope passed their
  own checks.
- The router's scores are bf16 and tie often: the 8th and 9th largest were equal on 29% of
  the token-by-layer rows of four ChartQA prompts, and the 8 largest recomputed from the
  scores were another set than the model chose on 17%. The model's choice was a valid top 8
  on every row. `_internals/routing.py` already reads the experts the router returns; the
  spec's caveats say why they must not be recomputed.
- `-vl` runs one multimodal input at a time: its family (`qwen3_5_moe`) is not in
  `BATCHED_MULTIMODAL_FAMILIES`, because batched answers were not checked against single
  ones.
- Tests: a tiny `qwen3_5_moe` model in `tests/tiny_whitebox.py` joins the hybrid and the
  mixture-of-experts test families.

### Added — triage layers for `pass_lens`, `pass_patching` and `router_usage` (`rules-6`)

The three analyzers were run by hand so far. They are now candidates of triage layers that
the runner adds by the model's capabilities (`rules.layers_for`). None is part of `LAYERS`,
for the reason the two `loop_contrast` layers are not: a layer no tool can answer still
counts as a coverage unit.

- A looped model with a pass count to set (`LOOP_PASSES`) gets four more layers, two on
  route U and two on route S, each pair under one key so the routes share observations and
  PASS controls:
  - `Ul` (after `Up`) and `Sl` (after `S3`, the layer-by-layer readout) run
    `pass_lens(target="prediction")`. Carded readings: `pl_top1_flip_rate`,
    `pl_gain_fewer`, `pl_gain_more`, `pl_kl_max`.
  - `Ux` and `Sx` run `pass_patching(donor="fewer")`, with `donor="more"`
    (`pass_patching_more`) as the fallback. Carded readings: `xp_effect`,
    `xp_donor_flips`, `xp_share_last`, `xp_share_media`, `xp_share_text`. The step's own
    check (all positions in the donor's state give the donor's logits) is its fidelity
    verdict; a run that fails it is `unfaithful`.
  - Both steps read the first generated token (`first_token`), so they are not applicable
    where outputs reason before they answer.
- A mixture-of-experts model whose routers can be read (`ROUTING`) gets `Sr`, the last
  layer of route S: `router_usage(n_shuffles=0)`. Carded readings: `ru_load_entropy`,
  `ru_top_weight`, `ru_media_text_js`, `ru_pass_overlap`. This also holds for `hf_local`
  mixture-of-experts specs that do not loop (the Qwen3-MoE family), whose route S had
  four layers before.
- `Analyzer.config_gap(model)`: why an analyzer, configured as it is, has nothing to run on
  a model that has every required capability; `None` by default. The triage gate asks it
  before anything is spent and reports the step `unsupported`. `pass_patching` answers it
  for a donor pass count the model does not offer, and for a single-pass donor (or run) on
  the Inkling 2 loop, whose first pass reads no messages; the second case used to raise
  after the first case's forwards.
- `RULES_VERSION` is `rules-6`: a report of `rules-5` is refused by the validation, as
  after every change of the rules.

### Changed — residual writes carry the whole site state on block-state stacks (Inkling 2)

An Inkling 2 layer reads more than the hidden state it is called with: the block states
(the hidden states that entered earlier block-boundary layers) and, from the second pass
of the looped block on, messages read from what the previous pass left. Residual patches
were refused there. They now write all of it.

- `analyzers/_internals/carried.py`. The site state at an execution step is, per position,
  `[hidden | block states | the previous pass's block states after its first and its last
  hidden state]`, one tensor that is sliced and stacked like a hidden state.
  `residual_hooks(..., carried=True)` captures it (on a plain stack it is the hidden
  state), and a write on such a stack takes a state that wide, or one without the last
  part, which leaves the messages alone. A narrower write is refused.
- The model keeps the block states in a local variable of its forward and appends the
  hidden state it holds after a boundary layer, so replacing a layer's arguments would
  give one block state two values. The hooks sit on every layer, on the message reader and
  on the final reader, keep the block states as the model would carry them had its
  variable been written, and hand them to every later reader of the chain the step belongs
  to. The messages of the rest of the pass are computed again from the written memory. As
  on Dory, a later pass starts again from the receiving run's state before the loop.
- Checked against the model, on two toy Inkling 2 loop stacks (tests) and on
  TML-d24-varloop in bf16 (3 ChartQA cases, 143 to 319 tokens, 16 of the 48 steps):
  a run's own state written back changes no logit (0.0); with noise on every embedding
  and every position's clean state written at one step, the logits are the clean run's
  (0.0) before the loop, in the last pass and after it, and stay 32 to 44 logits away
  inside an earlier pass, as they should. On the toy stacks also: a write at the embedding
  output equals the model run on those embeddings, and the gradient with respect to a
  site state matches a finite difference of writing to it.
- `patchscope`, `causal_trace` and `attribution_patching` capture and write site states,
  so they run on the Inkling 2 loop specs. Nothing changes on other models. On the 26
  ChartQA cases of a triage sample of TML-d24-varloop (3 passes): `patchscope` passes its
  own check (0.0) and reads the run's answer late (mean first depth 0.83 of 48 steps; the
  probability jumps at the first layer after the loop); `causal_trace` traces 23 cases,
  restoring the media embeddings recovers 1.0 and the hand-off sits at depth 0.80 to 0.85;
  `attribution_patching` on 6 cases passes its own exact check on 3 (pooled gap 0.31 of
  the media effect), so its estimates are weak on this model and say so.
- A side-state layout the hooks do not know is still refused, and the triage gate says so
  beforehand (`Analyzer.writes_residual`).
- `path_patching` does not run on Inkling 2: the attention has no output projection that
  splits into heads. `Analyzer.splits_heads` (set on `path_patching` and
  `head_attribution`) and `heads.head_gap` let the triage gate report that as unsupported
  instead of failed.
- A file was added to `_internals`, so every analyzer's tool version changes and entries
  of older ledgers are measured again when read back.

### Added — pass patching (looped models)

- `pass_patching` (`HIDDEN_STATES` + `LOGITS` + `LOOP_PASSES`): which positions carry the
  difference a pass count makes. The donor is the same input at another pass count
  (`donor="fewer"`, the default: one pass fewer; `"more"`; or a count). The state entering
  the donor's last pass is written into the run's own last pass for the answer position,
  the media tokens and the other prompt tokens in turn, and each group's share of the
  margin difference is reported (`xp_share_last`, `xp_share_media`, `xp_share_text`), with
  the group that alone brings the donor's answer where the donor answers differently
  (`xp_flip_group`). `n_points > 1` repeats the patch at layers further into the last pass.
- With every position written the run's last pass starts from what the donor's started
  from, so the logits must be the donor's. The analyzer checks this on every case and
  raises `FidelityError` otherwise (`patch_fidelity`). The difference was 0.0 on Dory 1.0
  4B (2 passes, donors 1 and 3) and on TML-d24-varloop (3 passes, donors 2 and 4).
- On the Inkling 2 loop the state entering a pass includes what the previous pass left for
  its messages; a first pass has none, so neither the run nor the donor can be a single
  pass there.
- It reads the first generated token. On the 26 ChartQA cases of TML-d24-varloop the two
  counts differ by a logit or more on 9 cases (donor 2) and 8 (donor 4), and the donor
  answers differently on 4. Mean shares with one pass fewer: answer position 0.25, image
  tokens 0.15, other prompt tokens 0.29, with single cases from -1.3 to 1.2, so no group
  carries the difference by itself. Deeper into the last pass the answer position's share
  rises to 0.60 and the other prompt tokens' falls to 0.10. On Dory's GSM8K sample one
  case of 14 is traceable: the first token there starts the reasoning.
- Not part of the triage rules.

### Added — pass lens (looped models) and router usage (mixture-of-experts models)

Two read-only analyzers and the capability the second one needs.

- `pass_lens` (`LOGITS` + `LOOP_PASSES`): the next-token distribution at the end of the
  prompt at every pass count, one forward per count, against a target fixed at the run's
  own count (`prediction` or `gold`). Per case: the target's probability and margin per
  count, the first count at which it ranks first (`pl_formed_pass`), the count from which
  it stays first (`pl_settled_pass`), the gain at the best count below and above the run's
  (`pl_gain_fewer`, `pl_gain_more`), how often the first-ranked token moves
  (`pl_top1_flip_rate`) and the largest shift of the distribution (`pl_kl_max`).
  A run at `k` passes is the run's own pass `k` read through the output section: a pass
  does not know how many follow it, and the hidden states up to the end of pass `k` are
  equal in a `k`-pass run and in a run at the largest count (difference 0.0 on Dory 1.0 4B
  at 1 to 4 loops and on TML-d24-varloop at 1 to 5 passes, bf16, 3 cases each).
  It reads the first generated token, like the other lenses: where the output reasons
  before it answers, that token starts the reasoning. On 14 GSM8K cases Dory's first token
  is the same at every count for that reason. On the 26 ChartQA cases of a triage sample of
  TML-d24-varloop (run at 3 passes) the gold answer's first token ranks first at some
  count for 12 of the 13 PASS cases (for 10 of them from the first pass on) and for 3 of
  the 13 FAIL cases; the first-ranked token moves at 35% of the other counts for FAIL
  cases and 6% for PASS cases.
- `Capability.ROUTING`: a mixture-of-experts decoder whose routing can be read. `hf_local`
  grants it to a spec with `is_moe` and `ModulePaths.router` (the Qwen3-MoE, Qwen3-VL-MoE,
  Qwen3-Omni and Inkling 2 loop specs). It counts as a stack capability, so an analyzer
  that needs it runs on a looped model only when it addresses execution steps.
- `analyzers/_internals/routing.py`: `routing_capture` hooks each layer's router and keeps
  its scores, the experts it chose and their weights per execution step. The choice is the
  model's own where the router returns it (transformers 5; the Inkling 2 loop router adds
  a correction to the scores before it picks); a router that is a bare linear layer
  (Qwen3-MoE on transformers 4) is read as its layer reads it, top-k of the softmax.
- `router_usage` (`ROUTING`), in the new package `analyzers/routing/`: per case, how evenly
  the experts are used, the share of experts used, the weight of a token's strongest
  expert, how differently media and text tokens are routed, and on a looped model how many
  of a token's experts a looped layer chooses again in the next pass, beside the overlap
  of two unrelated choices. For the batch: the same per step, and the FAIL / PASS
  difference in expert load next to the same number with the labels shuffled.
  On the same 26 ChartQA cases of TML-d24-varloop (128 experts, 8 per token, 48 layer
  executions): a looped layer keeps 59% of a token's experts from one pass to the next
  (unrelated choices: 3%), media and text tokens differ by 0.36 (Jensen-Shannon, 0 to 1),
  and FAIL and PASS cases do not differ in expert load (0.0062 against 0.0066 with shuffled
  labels).
- Neither is part of the triage rules.

### Changed — white-box reads and edits are addressed by execution step

A looped forward returns one hidden state and one attention map per layer execution (Dory:
36 / 56 / 76 / 96 at 1 to 4 loops; TML-d24-varloop: 24 / 36 / 48 / 60 / 72 at 1 to 5
passes), and a hook on a looped layer fires once per pass. `analyzers/_internals` indexed
both by layer module. It now addresses execution steps: step `s` is the `s`-th layer
execution of a forward, in the order the model runs them. On a plain decoder a step is a
layer, so nothing changes there.

- `evalrx.core.execution`: `ExecutionPlan` lists the executions (layer module, call, pass,
  section) and is read from the live config at every use, so it follows
  `Model.at_loop_passes`. `hf_local` leaves the spec's `LoopSpec` on the loaded module, and
  a looped spec's `Trace.extras["execution"]` says which execution each hidden state and
  attention map belongs to.
- `_internals/sites.py`: `StepClock` counts a layer module's calls within one forward, so a
  hook knows which step it is in. A looped module without the mark is caught at the first
  forward, when a layer runs more often than the plan says.
- `residual_hooks` / `batched_patch` take steps; `step_inputs` is new. A capture reads what
  the layer reads: at the first layer of a pass that is not the previous step's output (Dory
  adds its input section's output back in; Inkling restarts from the state before the
  block). On a stack whose layers read other state besides the hidden state they are called
  with (Inkling 2: block states, the previous pass's messages) captures work and patches
  are refused.
- The attention tap counts executions: an `AttentionEdit`'s `layers` are steps, `on_probs`
  gets the step, and the fidelity check expects every execution of a softmax layer.
- `DecoderStack` gains `plan`, `n_steps`, `step_attn`, `step_kinds`, `n_softmax_steps` and
  `side_state`; its other lists stay indexed by layer module.
- `Analyzer.execution_steps` (default `False`): on a looped model a white-box analyzer runs
  only when it sets this. The others are refused there (`LoopedStackError`, the registry's
  selection, the triage gate, the probe catalog), so an analyzer that still indexes the
  decoder by layer module cannot report numbers read from the wrong executions.
  `Analyzer.writes_residual` lets the triage gate say beforehand that a residual patch is
  not possible on a stack with side state.
- `Analyzer.taps_attention` (set on `attention_knockout`, `attention_sensitivity`,
  `attention_temperature`, `generic_attention`): the triage gate asks the analyzer's own
  check (`check_editable_attention`) before the run. On a model whose attention the tap
  cannot act on (latent or unverified semantics, e.g. the Inkling 2 loop specs) the action
  is now `unsupported` with that reason. Before, the gate let it through and the analyzer
  raised, so the action was typed `failed`, the battery stopped after its first chunk and
  `battery_covers_sample` was false for it.
- Moved to execution steps (23 of the 26 white-box analyzers). Their findings carry
  `execution` on a looped model, and `n_layers` there counts executions.
  - Attention edits and readouts: `attention_knockout`, `attention_sensitivity`,
    `attention_temperature` (bands are thirds of the executions), `embed_lens`,
    `patchscope`, `gradcam` (the depth or patch site is a step), `generic_attention`
    (relevance is propagated through the executions), `logit_lens`, `layer_contrast`,
    `tuned_lens` (one hidden state per execution).
  - Trace readers: `attention`, `attention_rollout`, `attention_sink`,
    `relative_attention`, `cka`, `linear_probe`, `token_entropy`. They read the maps and
    states in the order the forward returned them, so a layer index or a depth is one of
    the executions. `attention_rollout` adds a note: the product follows the executions
    and not the state a looped model carries around its block.
  - Media patching: `causal_trace`, `attribution_patching`, `path_patching` (sites,
    depths and senders are steps; all three declare `writes_residual`). `causal_trace`
    does not look for the media hand-off inside a pass before the last
    (`partial_restore_layers`): each later pass starts again from the state before the
    loop, which stays corrupted, so a restore there is partial by construction. On the
    toy Dory, restoring the whole clean state at the first step of the last pass gives
    back the clean logits and at the first step of pass 1 it does not. `mixer_hooks`
    reads and overwrites the heads' outputs by step, and `path_patching` names a sender
    by its execution (`L7@2.H3`; `L7.H3` on a plain stack, as before).
  - Weight edits: `weight_edit_structure`, `weight_edit_audit`,
    `weight_edit_continuation_audit`. They act on parameters and read the model's own
    logits. An edited weight of a looped block is used once per pass, and the steering
    control's constant shift is now the edit's mean effect per use; the sum over the
    passes was divided by the number of cases alone, which is the same number on a plain
    stack.
- Not moved (3): `head_attribution` stays closed on a looped model and says why
  (`Analyzer.looped_stack_reason`). It splits the answer margin into the heads' writes,
  which needs a residual stream that is the sum of those writes. Dory's layers interpolate
  towards a normalised update on the unit sphere and the stream is normalised again before
  each pass, and an Inkling 2 layer also reads block states, so a write of an earlier pass
  does not reach the final residual unchanged. `head_capture` refuses a looped stack for
  the same reason. `opera` and `vcd` are stubs that raise `NotImplementedError` on every
  model; on a looped one they are closed with that as the reason.
- `readout_direction` folds a head's per-token logit scale into the direction (Dory), like
  `unembed_weight()` does for the lens readouts.
- `HFLocalModel.unembed_weight()` folds a head's per-token logit scale into the weight
  (Dory's `DoryLMHead`), so a lens readout `W @ norm(h)` is the head's own output. With
  the bare weight the readout of the final state named another token than the model on
  over half the positions of a random-init Dory.
- `hf_local` grants `ATTENTION`, `HIDDEN_STATES`, `LOGITS` and `GRADIENTS` on a looped spec.
- `dory1.0-4b` is `AttnSemantics.STANDARD`: on the checkpoint (eager, bf16, 1 to 4 loops)
  the tap engages every execution and reproduces the logits exactly, and writing a step's
  own state back changes nothing. The Inkling 2 loop specs stay `UNVERIFIED`: their
  attention has per-token sinks, which the tap does not reproduce and refuses.

- Fixed: the Inkling 2 loop specs divided the processor's image grid by
  `vision_config.spatial_merge_size` (2), but that grid is already the grid of image
  tokens (448 x 448 gives `[1, 12, 12]` and 144 placeholders). A trace's
  `image_spatial_shape` was 6 x 6 and its `TokenTypeMap` placed 36 patches for 144 image
  tokens. Neither fits 144 values, so the image maps of `relative_attention`, `gradcam`
  and `generic_attention` came back as flat vectors and their spatial features were read
  off a line instead of a grid. Readings that use only the image positions were not
  affected. The specs now set no merge size.
- Checked on the checkpoints (CPU, float32): on Dory at 2 loops a forward returns 56
  attention maps whose rows sum to 1, and the trace readers run on them. On
  TML-d24-varloop at 3 passes it returns 48 maps, token x token, whose mean row sum runs
  from 0.33 to 0.92 because the per-token sinks take the rest; the readers run, the
  three media patching analyzers are reported unsupported (block states), and
  `head_attribution` is closed on both.

Every analyzer's tool version includes `analyzers/_internals`, so ledger entries of
white-box and black-box steps written before this change are measured again on read-back.

### Changed — `exact_or_numeric` reads a number with its unit as the number

Against a gold that is a number, an answer that is one number followed by its unit is
now read as that number: `Answer: 5 pounds`, `$2 per hour`, `13 years.`,
`4.3 billion British pounds`, and a number closed by a period (`Answer: 5.`). Before,
all of these were FAIL labels. The task's numeric tolerance applies as before. Not read
as a quantity: a second number (`57 and 58`, `3 out of 4`), text before the number
(`about 5`), or a word that joins two quantities (`2 and a half hours`, `5 or more`).
The unit is not converted or checked, since the gold names none; a gold that is text is
matched as text. `answer_key` reads the same number, so `5 pounds` and `5` are one
answer for the triage checks.

Measured on saved outputs (greedy): Dory 1.0 4B on 128 GSM8K questions had 13 / 11 / 13
such FAIL labels at 1 / 2 / 4 loops (accuracy 0.734 / 0.820 / 0.812 before, 0.836 /
0.906 / 0.914 after); TML-d24-varloop on 96 ChartQA questions had 8 / 9 / 12 at 1 / 3 /
5 passes (0.573 / 0.625 / 0.625 before, 0.656 / 0.719 / 0.750 after). No PASS label
changed. Labels of other models on `exact_or_numeric` tasks change the same way when
Stage 0 is run again; saved baselines keep the labels they were written with.

### Added — looped transformers: three specs, the pass count as a run setting, a pass-count contrast

A looped transformer runs one block of its layers several times per token and reads the
number of passes from its config at every forward, so one loaded checkpoint answers
with less or more computation per token. Three specs are registered (transformers
>= 5.24). The first two were loaded and run on one A100 80 GB (7.5 GB and 49 GB in
bf16); Inkling 2 Mini has the second one's architecture and was not loaded here:

- `dory1.0-4b` (NVIDIA Nemotron-Labs Dory 1.0 4B, text): 8 input + 20 recurrent + 8
  output layers, 1 to 4 loops, the checkpoint's own count 2.
- `tml-d24-varloop` (Thinking Machines, text + image, MoE): layers 6 to 17 of 24 looped,
  1 to 5 passes, the checkpoint's own count 3.
- `inkling-2-mini`: the same architecture fixed at 3 passes.

They are reached by their spec key (`--model dory1.0-4b --backend hf_local`); the size
matrix of the released benchmark is unchanged. What comes with them:

- `ModelSpec.loop` (`LoopSpec`): the config attribute that holds the pass count, the
  counts the checkpoint may run with, and where the looped block starts and ends.
- `RuntimeConfig.arch["loop_passes"]` / `--loop-passes N` set the count for a run. It is
  checked against the spec before any weight is read. The run directory gets a `.p<N>`
  suffix, and `baseline.json`, the run log and the triage's model identity record the
  count the loaded model runs with (the checkpoint's own count when the flag is absent).
  A spec without a loop block records nothing, so earlier identities hold.
- `Capability.LOOP_PASSES` and `Model.at_loop_passes(n)`: a context manager that runs the
  calls inside it at `n` passes and restores the count, also when a call raises.
- `loop_contrast` (black-box, `GENERATE` + `LOOP_PASSES`): re-asks each case at every
  other pass count, the run's own count again as the baseline, and scores each answer.
  Its output has `prompt_contrast`'s shape (`by_strategy`), so the paired tests read it
  unchanged; per case it reports `pass_sensitivity`.
- Triage: `rules.LOOP_LAYERS` holds two layers that run `loop_contrast` under one key,
  so the routes share its observations: `Up` for route U ("does an answer that moves
  under re-sampling or rewording also move when the looped block makes fewer or more
  passes") and `Sp` for route S ("does a stable error survive when the looped block
  makes fewer or more passes"). `rules.with_loop_layers()` places each after the last
  black-box layer of its route (`U2`, `Sb`). The benchmark runner adds them only for a
  model with `LOOP_PASSES`. They are not in `LAYERS`: a layer no tool can answer still
  counts as a coverage unit, so adding one for every model would change the value of
  every candidate on the models that cannot run it. The carded readings compare FAIL cases with their
  PASS controls: `pass_flip_rate`, `pass_flip_fewer` and `pass_flip_more`, the share of
  the other counts (all, those below the run's, those above it) at which the answer
  differs from the answer at the run's own count.
- `ModelSpec.answer_prefix`: text appended to the rendered generation prompt. The
  Inkling 2 loop template has no switch that turns thinking off (at
  `reasoning_effort="none"` the model still writes a thinking message of 40 to 70 tokens
  on one-line questions), so those specs open a text message in the prompt.
  `--enable-thinking` clears the prefix. `ModelSpec.answer_stop` names tokens that end
  the generation where that message closes; no registered spec sets it.
- `ModelSpec.turn` (`TurnSpec`: the tokens that open a message, open an answer message's
  content, and close a message): `hf_local` generates to the end of the turn and
  `generate` returns the content of the last answer message. On a one-step question the
  opened message is the answer (1 or 2 tokens) and the turn usually ends there. On a
  multi-step question the Inkling 2 loop model reasons inside the opened message and
  then writes a second text message with the answer alone, sometimes after a thinking
  message. A turn cut by the output cap gives the last text message written so far, and
  an empty answer when it holds none. `logprobs` stops at the end of the first message.
- `inkling2_loop` joins `BATCHED_MULTIMODAL_FAMILIES`: on TML-d24-varloop-research in
  float32, greedy, at 1, 3 and 5 passes, padded batches gave the same text as single
  inputs on every input (12 text prompts, 4 images of one size, 4 of different sizes),
  logprobs within 1e-5. Dory is text-only and batches like any text spec (float32:
  identical; bfloat16: same texts, logprobs up to 0.04 apart).

White-box access on a looped spec is addressed by execution step; see the entry above.

### Added — one-command evaluation-log demo

`evalrx demo` runs the default explore + held-out-confirmation workflow on a
packaged 120-row sample of real VLM evaluation records, with no subject model,
model weights, images, or GPU required. The sample, data card, analysis
question, outcome column, and image-level grouping ship in the wheel; the user
only selects an installed, authenticated coding-agent backend. The README and
new `docs/getting_started.md` now lead with this path and a minimal own-data
JSONL example; the previous Quickstart remains available as **Workflows and API
Examples**.

### Added — `--reason-first`: Stage 0 can ask for the reasoning before the answer

A task's own prompt asks for the answer alone ("Answer with only the option letter."),
and Stage 0 then measures what the model answers in one token. On the four PuzzleVQA
answer-type scenes Qwen3.5-9B is 0.443 correct that way (1270 test questions, greedy);
asked to reason first it is 0.588 under a 1024-token cap, with 35% of the outputs
unfinished, and 0.761 under 4096 tokens with 6% unfinished. Its thinking mode under
4096 tokens is 0.576 with 38% unfinished. Most of what a triage run on those scenes
diagnosed was the missing room to reason.

`--reason-first` (off by default) puts "First think through the problem step by step,
then answer the question." before every question and gives the outputs at least 4096
tokens (`--max-new-tokens` overrides): `tasks.reason_first(task)` returns the task
with `reason_first=True`, `short_answer=False` and that cap, and `build_cases` writes
the instruction into every prompt, so Stage 0 and every step that re-asks a case use
it. With it:

- Stage 0 counts each output's tokens against the cap on a local model and records
  `finish_reason` (`length` at `cap − 1` tokens or more) and `output_tokens` per case,
  `n_at_cap` per pool. The H route's truncation fields read that count (provenance
  `token_count`); a short-answer task's `stop` is still the host's assumption, and a
  free-form task without the flag still falls back on the text's shape.
- A letter or yes/no task that declares no output contract gets the one of its kind,
  each case with its own options. On the stored reason-first outputs of the four
  scenes the output audits flagged 128 of 1188 finished outputs without it (the
  generic extractor takes the last line of the reasoning for the answer) and 46 with
  it; all 82 outputs at the cap fire as truncated either way.
- Triage steps that read the answer at the first generated token (`PlanStep.first_token`:
  `attention_knockout`, `causal_trace`, `attention_temperature`,
  `attention_sensitivity`, `gradcam`, `generic_attention`, `patchscope`, `tuned_lens`,
  `layer_contrast`) are `not_applicable` and cost nothing: after a reason-first prompt
  that token starts the reasoning. `run_triage` and `validate` take `answer_first`
  (default `True`); the report's settings record it.
- The media swap compares answers, not text. `modality_ablation` takes `answer_fn`
  (`(case, output) -> answer key`); the host passes the task's under the flag. Without
  it the analyzer compares the first 48 characters of the two outputs, which for a
  reasoned output is how the reasoning opens: on a first run the base "answers" of the
  N check read "we are given a visual puzzle with two rows of sh…". With it a case
  whose unablated output commits to no readable answer is not ablated, and an ablated
  output that commits to none gets `ablation_<slot>_unreadable` and no
  `grounded_in_<slot>` (N stays untested for it, with that reason).
- The rewording step runs without the wrapper that ends on "Answer:" (`ANSWER_CUED`
  in the controller: `question_frame`). After a reason-first prompt that cue makes the
  model answer at once (6 of 16 outputs of a first run were one letter), so an answer
  that moves under it compares a reasoned answer with an unreasoned one, not two
  wordings. The baseline and `instruction_frame` are left.
- A step's per-call output cap is raised to the host's when the host's is larger
  (the describe-first step's 256 tokens under a 4096-token run).
- Re-sampling draws a case's samples in one batch. `self_consistency` takes `batched`
  (off by default: one `generate` call per sample, so a seeded case draws the same
  samples whatever the backend's batch size); the host sets it under the flag, where
  each sample is a full reasoned output. Batched, a rerun draws the same samples only
  while the backend splits the batch the same way.

The triage's model identity carries `prompt_template` only under the flag, and no
default changed: a run without the flag measures what it measured. It does not read
every earlier observation back, because an action's identity includes a hash of its
analyzer's module: `modality_ablation` and `self_consistency` changed here, so a run
resumed on an earlier ledger measures those two steps again (same settings, same
readings up to the model's own run-to-run variation). The describe-first step on a
task whose own cap is above 256 tokens (GSM8K, HotpotQA, CHAIR) now runs under the
task's cap, which is a new action there. Not done: reading the white-box steps at the position where a
reasoned output commits to its answer (it needs the model's own reasoning fed back
as a prefix, which no backend takes yet). Not checked under the flag: the follow-ups
`format_sensitivity` (its own letter parser reads the last capital letter, which on an
output cut at the cap may be a letter of the reasoning) and `self_consistency` at ten
samples. Cost: every re-asking step pays the reasoning again. One generation at a
time, 5 samples of 8 cases took 49 to 69 minutes on Qwen3.5-9B against 7 minutes for
the swap; batched, the same two chunks took 14 and 21 minutes (a batch runs until its
longest sample ends, so the saving is about 3.3x, not 5x).

### Fixed — the linear-layer self-check no longer refuses on bf16 rounding

On a hybrid stack the edit-free self-check re-runs every linear-attention layer on
the sequence without the media tokens and requires the outputs before the first
media token to match the real ones within `fidelity_rtol` (1%) of the largest
value. The re-run is the same computation on a shorter sequence, so it matches to
rounding, and in bf16 rounding is close to that tolerance: 8 significant bits
make one spacing 0.39–0.78% of the value, and 1% is 1.3–2.6 spacings. On
Qwen3.5-9B one POPE case read 1.25% (3 spacings at one layer, a prefix of 4
tokens), `attention_knockout` reported `unfaithful`, and a triage run dropped the
step for the whole sample; the same eight cases in float32 read 1e-6 to 6e-6 and
give the same margins. Qwen3.5-2B stayed under 0.5% in ~2800 checks, so no
earlier result changes.

A layer now passes when its largest difference is within `fidelity_rtol` of the
largest prefix output **or** within `LINEAR_SPACINGS` (4) spacings of the output
dtype at that value (`analyzers/_internals/linear_mix.py`: `spacing`,
`prefix_matches`). In bf16 that is 1.6–3.1%; in float16 and float32 four spacings
are below 1% and `fidelity_rtol` decides as before. The tap check on the softmax
layers is unchanged. The verdict adds `linear_prefix_max_spacings` (per case and
worst) and `linear_spacings`. Because `analyzers/_internals` is part of every
tool's version, the action identities of all analyzers change: a run resumed on
this code measures again instead of reading an older ledger back.

### Changed — the triage scheduler finishes an exploration: it completes it, or closes it

Exploration drew, at every decision, among all the targets that fitted its share:
the completion of a step it had already begun on a route and a target it had not
started were alike, and nothing ended an exploration that found nothing. A begun
step needs cases before its reading can leave its band and the value takes it
over, and a run could stop with several explorations begun and none completed: on
PlotQA a step measured on 16 of a route's 90 cases was left there, and its
reading is one that runs which happened to complete it found and validated.

Two rules replace the draw over everything. *A begun exploration comes first*:
while the completion of one fits the share, the draw is among the completions
that fit, and a new target starts only when none does. *An exploration that has
looked enough is closed*: every reading of the step is measured on at least 8 of
the route's FAIL cases (all of them on a smaller route) and none is promising —
its 95% interval, narrowed from the cases measured to the route's size around
twice the difference seen, would still not lie outside its band
(`scoring.looked_enough`, `EXPLORE_MIN_FAIL`, `EXPLORE_STRETCH`). A closed
exploration is no target any more and its share goes to the next one; it opens
again if the route grows enough to change the projection. Decisions list it under
`explore_filtered` with the reason `looked enough: ...`, and the stop record now
carries `explore_targets` and `explore_filtered` too: what exploration was left
with.

The first rule alone moved the loss instead of removing it (the share went to the
first step begun, whatever it showed, and later targets never started). The
closing rule is a projection and not a fixed number of cases because readings
that were later validated first left their band anywhere between 4 and 40 FAIL
cases on three scenes' stored ledgers: a fixed depth that saved a third of the
cases on steps with nothing to find closed 6 of those 17 readings, and the
projection closed 2. Its two constants were chosen on those ledgers. The share
itself, the targets and the stop are unchanged. The scoring version is `score-7`.

### Added — fixed prices for the triage scheduler (`--triage-cost-table`)

The scored scheduler priced a candidate from the seconds its own run had
measured, and gave exploration a share of the measured spending. Two runs of one
configuration could therefore order their follow-ups differently when their
timings differed, and freeze different readings. `--triage-cost-table table.json`
(`run_triage(cost_table=CostTable.load(...))`) gives it fixed prices instead:
`{"axis": "wall_sec", "steps": {"<step key>": {"per_case": <s>, "fixed": <s>}}}`.
`per_case` is a step's price per case; `fixed` is a one-time price it pays with
its first action of a run, so a tuned-lens fit is no longer spread over the
cases of its first chunk. With a table the scheduler prices every candidate,
and counts what the evidence and exploration have spent, at the table's prices,
and reads no measured time when it decides; a step the table does not list gets
the table's median price per case. Budgets are still checked against the
measured spending. The report records the table (`cost_table`), each decision's
`cost_basis`, and the evidence at the table's prices beside what it measured
(`cost.table`). Without a table nothing changes, and the report says its
decisions were priced from measured costs. The scoring version is `score-6`.

### Added — held-out confirmation that respects groups

Rows cut from one underlying item (frames of a clip, one prompt answered by
several models) are not independent. `evalrx explore --group-col COLUMN` and
`split_records(..., group_col=)` keep each group on one side of the split, and
`holdout_confirm(..., group_col=)` resamples whole groups for every interval.
`evalrx.stats.weighted_bootstrap` is the cluster bootstrap behind it, and
`compare(a, b, paired=False, cluster_by=(groups_a, groups_b))` is the clustered
two-group comparison. A `two_group` sufficient statistic may carry
`clusters_a` / `clusters_b`. When no group column is named, the profile
suggests columns that look like one (`DatasetProfile.suggested_group_columns`)
and a held-out run reports how many held-out rows share a group with an
explored row. `docs/holdout_confirmation.md` is the guide;
`docs/validation/holdout_calibration_20261121.md` has the calibration.

### Added — more comparisons a frozen recipe can ask for

A recipe may carry `where` (a subgroup condition), `design: stratified` with
`strata`, `design: did` with a `modifier`, `design: dose_response` with fixed
`bins`, and `expect` (`>`, `<`, `abs<` a bound, or `nonzero`). `abs<` is how a
control is written: it holds only when the whole interval is inside the bound.
Recipes may call `has_word(column, "word")` and `contains(column, "text")`.
A numeric outcome is supported (differences of means). Signals whose claim
holds list `representative_cases`, chosen at each side's median.
`evalrx.analysis.holdout_designs` implements the designs.

### Added — host-checked predictions and structured experiment plans

A hypothesis may carry `predictions` about named signals; the host checks them
on the held-out rows and reports `host_verdict` without a model. `experiment`
(`data_needed`, `operation`, `expected_result`, `falsified_by`) replaces a
free-text plan for an intervention. `HypothesisAgent` asks for both.

### Added — data card, leakage check, keyword recipes

`--data-card` (or `--row-unit`, `--row-extraction`, `--outcome-threshold`,
`--deployment-aggregation`) records what a row is and how the table was built;
answers and gaps are printed in the report's caveats. The profile flags
columns that almost fully determine the outcome
(`DatasetProfile.leakage_suspects`). `--group-col` / `--time-col` name column
roles explicitly, and calendar-like names and ISO date values are recognised
as time. `--text-col` freezes over-represented words as recipes on the
exploration half and re-tests them on the held-out half
(`evalrx.analysis.keywords`).

### Changed — every held-out claim is corrected, and the header says how

All held-out claims — one per adjudicated signal, one per hypothesis
prediction — share one Benjamini-Hochberg family; `reject` on a signal now
means its claim survived that correction, and `raw_reject` keeps the
uncorrected verdict. In-sample `two_group` candidates get a p-value and their
own BH family instead of an uncorrected interval check. `adjudication.method`
names the correction actually applied (`"BH"`, `"e-BH"`, `"e-BH + BH"`, or
`"none"` when nothing could be tested); it no longer says `e-BH` for an empty
family. Two-group comparisons of a binary outcome with independent rows use
the exact test for their p-value (`evalrx.stats.two_group_exact_p`).
`compare(..., paired=False)` reports its method as `two-sample bootstrap
(unpaired)` unless clusters were given.

### Changed — the held-out judge follows `--backend`

`--judge-backend` (default `same`) picks the judge; it no longer requires the
Claude CLI on a run that used another backend. `--judge-model` defaults to
`claude-opus-4-8` only on a Claude backend. `confirm_report.json` records
whether the judge is the model that proposed the hypotheses and warns when it
is or may be.

### Changed — row limit and sandbox

A host load that drops rows at `--max-rows` says how many were dropped and
that the kept rows are not a random sample
(`load_records_from_path(..., info=)`). `explore(..., out=)` deletes the
temporary sandbox, which holds a copy of the data, once the artifacts are
written; `--keep-sandbox` / `keep_sandbox=True` keeps it. Recipes are refused
if any of their expressions reads the outcome column, whatever its name.

### Changed — Stage 0 labels a sampled case by the majority of five answers

A sampling model can answer one case both ways, so one answer labelled the case
by chance. On Qwen3.5-2B / BBH causal judgement at T=0.6 (32 cases), two
independent Stage 0 passes gave a case the same label 17 times out of 32.
`CaseDiscoveryAgent(n_samples=k)` now draws `k` answers per case in one batch
and labels the case by their majority; with five, the same two-pass check gave
25 of 32. `case.observed` is the first answer that earned the label, so scoring
it reproduces the label, and `case.metadata["discovery_votes"]` holds the count.
A failed sample does not vote; an even split is `UNKNOWN`. The default stays
one answer per case.

The benchmark runner uses five when the task samples and one when it decodes
greedily; `--label-samples` sets it. `baseline.json` gains `label_samples`,
`n_split` (cases that answered both ways) and each case's `votes`. Stage 0
generates five times as much: 107-114 s became 516-521 s on those 32 cases.
The labels are steadier, not settled: 9 of the 32 cases passed 4 to 6 times in
10, and no vote count makes such a case's label repeatable.

An answer picked to agree with the label is not a fair sample of the model.
Discovery therefore keeps the first answer it drew
(`case.metadata["discovery_first_answer"]`, when it is not the one in
`observed`), and `recorded_draw(case)` returns it. The fix stage reads
`recorded_draw` wherever it compares a candidate with the unmodified model: the
first baseline sample, the text a coded pipeline's plain call is replayed from
and anchored on, the frozen-model control, the fallback of a spec's
baseline-override gate, and the `baseline_answer` handed to a registered
repair. Reading `observed` there would hand a candidate that changes nothing
the majority answer and score it against single answers.

### Fixed — the fix search on the explore partition is in the run log

`loop.run_fix` searches on the explore partition with `record=False` and then
confirms one candidate. `record=False` muted the whole recorder, so the run log
held the confirm phase only: none of the model calls of the candidates that were
searched, and none of the judge calls that proposed them. It now leaves out only
the `fix` outcome event, which the caller writes once for the combined result
(`FixRecorder.muted()` became `without_outcome()`).

### Changed — hf_local batches multimodal inputs and logprobs; the last per-case loops batch

`hf_local` now has one batching path for text and multimodal specs. Each input
is encoded on its own, as a single call encodes it, and the encodings are
stacked: token-level tensors are left-padded, image and audio tensors are
concatenated. `generate` is `generate_batch` with one input. A long list is
encoded a window of four batches at a time, so the encodings alive at once do
not grow with the list, and inputs that carry different tensors (with an image,
without one) batch separately. A multimodal family
batches only when it is listed in `BATCHED_MULTIMODAL_FAMILIES`; the others run
one input at a time, as do inputs whose media tensors do not stack. Listed, each
checked on a real checkpoint in float32 with greedy decoding and inputs of
different sizes (batched text identical to one-at-a-time text on every input;
logprobs within 1e-3): `qwen3_5` (Qwen3.5-2B, 10/10), `qwen2_5_vl`
(Qwen2.5-VL-3B, 10/10), `qwen3_vl` (Qwen3-VL-2B, 10/10), `qwen2_vl`
(Qwen2-VL-2B, 10/10), `qwen2_audio` (Qwen2-Audio-7B, 8/8). Not listed because no checkpoint was at hand: LLaVA,
InstructBLIP, Gemma 4, GLM-4V, Kimi-VL, Llama 4, the Qwen omni models and
Nemotron omni.

`Model.logprobs_batch(inputs)` is new: `hf_local` runs it in padded batches and
ends each row at its own end-of-sequence token, `vllm_offline` hands the engine
the whole list, and every other model calls `logprobs` per input,
`Model.concurrency` at a time. The run log records one
`logprobs` call per input with its `batch_size`.

Analyzers:

- `context_shap` asks every context ablation of every case in one round.
  `_shapley.coalitions()` lists the coalitions `shapley_values` will evaluate
  for given arguments; the sampler never looks at a value, so they can be asked
  up front.
- `vl_shap` and `mm_shap` score every masked input of their case up front with
  `logprobs_batch`; `vl_shap` does it 64 masked images at a time, since each is
  its own copy of the image (a caller-supplied `region_score_fn` / `score_fn` is
  still called per coalition).
- `calibration` scores its cases' logprobs in one batch and asks each case on
  its own only when that batch fails.
- `arith_audit(generate_missing=True)` and `answer_extraction_audit(reask=True)`
  generate their missing chains and re-asks as one batch.

Left as they are: `verbalized_confidence` and `logprob_entropy` make one model
call for one case, so there is nothing to batch (`calibration` is the batch-level
counterpart of both, and the M1 routes pair them with it).

Fixed on the way: `verbalized_confidence` built its question as
`str(case.inputs) + elicit`, a bare string, so a vision model was asked without
the case's image. It now keeps the inputs and replaces the prompt.

### Changed — the examples follow the package's default Claude model

No example names a Claude model any more. `deco_hallu`, `deco_chair`,
`deco_miss`, `deco_pope`, `musicavqa_videollama2` and `llm_benchmark` read
`judge_model` / `codegen_model` from `config.yaml` when present and otherwise use
`ClaudeModel.DEFAULT_MODEL` (currently `sonnet`); their configs no longer set
either. `deco_hallu_explore`, `mmau_qwen2_audio`,
`audiocaps_hallucination_qwen2_audio` and the `chartqa` / `spatial457` examples
do the same for an empty `--judge-model`, and their compose commands no longer
pass `--judge-model claude-opus-5`. In the audio, `chartqa` and `spatial457`
examples the coder now gets the judge's model; with an empty name it had used
the CLI's session default. Effort settings are unchanged.

`llm_benchmark` had pinned a full model name on purpose, so that two runs share
one judge. Its config now says to set `judge_model` to a full name for runs that
will be compared.

`mmau_qwen2_audio/run.py` read `coder_cfg` before assigning it and stopped with
`UnboundLocalError` on every run without `--paper-method-only`; fixed.

### Fixed — a generated probe no longer loses its input file to the agent that wrote it

M1 sometimes logged `sandbox produced no parseable result` for a generated
probe. The coding agent writes the script in the sandbox directory, where the
host had already put the cases file. In 3 of 19 sessions the agent tried its
script by overwriting that file with two invented cases and deleted it
afterwards, so the real run failed with `FileNotFoundError`.

`ExperimentSandbox.put(name, data)` places a file the generated code will read
and keeps its content; `run()` writes back any such file that was changed or
removed. The M1 probe generators, the M2 statistics-tool generator, the explore
agent and the M5 experiment writer place their inputs with it
(`SandboxProtocol` gained `put`). The two probe prompts now say the file is the
real data and must be left alone. With both changes, 12 of 12 sessions produced
a result.

A failed probe run is logged with what happened (`the probe script exited with
code 1: FileNotFoundError: …`, `was killed after 60s`, `printed no readable
PROBE_RESULT_JSON= line`) in place of the one fixed sentence.

### Changed — the fix stage asks the model in batches and has no thread pool

`FixAgent`, `CandidateValidator`, `PipelineCoder` and `run_coded_pipeline` no
longer take `concurrency`. The fix stage hands the model the calls that do not
depend on each other and the model runs them its own way, as M1 does:

- The fresh baseline samples are one `try_generate_batch`; so is a template
  candidate.
- `run_pipeline(model, case, spec, score_fn, capture=, call_logger=)` is replaced
  by `run_pipelines(model, cases, spec) -> list[PipelineRun]`. Every case and
  every one of a spec's `n_samples` passes advance together, one round of
  generation per strategy step. A `PipelineRun` carries the rendered prompt, the
  outputs, the winner and each model call; the caller scores the winner.
  `SpecPipelineModel` gained `generate_batch` on the same path.
- The coded-pipeline bridge answers the calls that arrive within 50 ms of each
  other as one batch, from one host thread. The coder prompt now asks for one
  thread per case instead of `max_workers=8`.
- Registered repairs, visual search and the matched baseline call a method on
  the model that hooks it while it generates; they run one case at a time.
- The fresh baseline is measured once for a model and a set of cases (their
  prompts and recorded answers) and shared by every tier of the search. Each tier had drawn its own 64 samples, so the
  tiers of one e-BH family were paired against different baselines.

`Model.concurrency` (default 1) is how many `generate` calls the default
`generate_batch` runs at once. The `api` backend sets it from
`RuntimeConfig.concurrency`; a `Model` subclass that calls an endpoint sets it on
itself. `APIModel` no longer overrides `generate_batch`.

This also removes a fault in the previous entry's change: with `--concurrency`
defaulting to 8, the benchmark passed 8 to `FixAgent` on `hf_local` too, so eight
threads generated on one in-process model. In the one run that had it, on a
shared GPU, the fresh-baseline step took 64 min; it took 25 min serially.

The `llm_benchmark` example drops `fix_concurrency`; its `concurrency` setting
now covers M1 and the fix stage as well.

### Changed — one setting for requests in flight against an API backend

`RuntimeConfig.concurrency` (default 8) is how many requests an API model has in
flight, in every stage. `ProbeAgent` runs in-process analyzers one at a time on
the calling thread and each sends its questions as batches; `max_workers` now
only bounds Docker-mode analyzers. Before, up to 8 analyzers ran in threads,
each asking one question at a time. `CaseDiscoveryAgent` no longer takes
`concurrency`: it makes one batch call and the backend decides. The benchmark's
`--concurrency` sets `RuntimeConfig.concurrency` for the `endpoint` and `gemini`
backends and defaults to 8 (was 1, and applied to Stage 0 only). The benchmark
run config no longer records `m1_workers`.

### Changed — M3 rewrites a test that names evidence M2 did not measure

M4 does not judge a hypothesis whose test names only identifiers with no M2
result (a signal name the judge made up, a case id): it reports the test as
unmet. In one 22-minute run that was three of six hypotheses. M3's proposal call
now checks each test the way M4 will and, when one is unmet, asks the judge once
to rewrite it against the signals that have a result, or in plain words. As with
the plain-language check, the second answer is accepted as it is.

### Changed — M1 is bounded by default

`ProbeAgent` now caps a probe round at 6 analyzers (`max_analyzers=6`; `None`
removes the cap) and at 30 minutes (`time_budget_sec=1800`; 0 removes it). An
analyzer that has not started when the time is spent is skipped and named in
the selection rationale. The agentic benchmark path had neither limit: one run
selected 17 analyzers and spent 10,081 s in a single M1.

While M1 runs, the console prints the plan and one line per analyzer as it
finishes (`RunLogger.progress`); it printed nothing until the stage ended.

Nine analyzers explain one input and read only the first case of a batch
(`rise`, `vl_shap`, `mm_shap`, `logprob_entropy`, `self_consistency`,
`verbalized_confidence`, `attention_rollout`, `cka`, `token_entropy`). They now
declare `single_case = True` and selection does not offer them on a batch of
several cases, where they gave M2 one row. A caller that names one
(`analyzers=[...]`) still gets it.

A selection is no longer padded up to `max_analyzers`: the static selector
replaces a choice that cannot run, it does not add analyzers the judge or the
caller did not ask for.

### Added — batch generation is part of the `Model` interface

`Model.generate_batch(inputs, **kwargs)` returns one answer per input, in order.
`hf_local` pads a text-only spec's prompts into batches of
`RuntimeConfig.batch_size` (default 32, longest first, halved on a CUDA
out-of-memory error); `vllm_offline` passes the engine the whole list, where it
sent one prompt per call before; `api` keeps `RuntimeConfig.concurrency`
(default 8) requests in flight; every other model asks one at a time.
`try_generate_batch` returns an input's exception in its place. Multimodal specs
on `hf_local` still answer one input at a time.

Measured on Qwen3.5-2B, 24 BBH causal-judgement prompts, one GPU: greedy
decoding 217 s one at a time and 19.8 s batched; sampled at the benchmark's
settings (2048-token cap) about 20 s per prompt one at a time, and batched 4.3 s
at a batch size of 16, 2.8 s at 32 and 1.6 s at 64 (8.4 GB peak).
In float32 the batched answers equal the single ones on 16 of 16 prompts. In
bfloat16 they differ after the first tokens, including for an unpadded batch:
half-precision rounding depends on the batch shape.

`evalrx.core.analyzer` adds `Ask`, `Probe` and `run_probes`: an analyzer writes
its per-case logic as a generator that yields an `Ask` for the answers it needs,
and `run_probes` batches each round across the cases. `labelled_answers` reads
`case.observed` and asks only for the cases without one.

Analyzers now on batches: `prompt_contrast`, `cot_faithfulness`,
`perturbation_battery`, `modality_ablation`, `coverage_verification_gap`,
`calibration` (its verbalized-confidence questions), `self_consistency`,
`selfcheck_consistency`, `format_sensitivity`, `knowledge_reasoning_split`,
`self_repair`, `step_rollout_value`, `termination_audit`, `contamination_score`,
`rise`; Stage 0 (`CaseDiscoveryAgent`) on a local backend; and
`ProbeGenerator`'s output collection. Within one analyzer the calls now go out
round by round across cases, not case by case.

### Changed — decoding settings belong to the model

`RuntimeConfig.sampling` holds the decoding a model is deployed with;
`hf_local` and `jax_local` apply it to every `generate` call that passes none of
its own, and `vllm_offline` now reads `max_new_tokens`, `do_sample`, `top_p` and
`top_k` where it dropped them. The benchmark sets it from the Stage 0 settings.
Before, Stage 0 labelled the llm tasks under sampling (T=0.6) while analyzers,
which pass no arguments, ran greedy, so an analyzer's "baseline" was not the
answer the label described.

`pope` and `chair` score the answer the case was labelled on (`case.observed`)
and no longer ask for it again; `ProbeGenerator` reads it too. Analyzers that
pair a baseline against a changed prompt (`prompt_contrast`,
`perturbation_battery`, `cot_faithfulness`, `modality_ablation`) still ask for a
fresh one, now under the same decoding.

On `hf_local` this changes what the answer-changed signals mean when the model
is deployed with sampling: a flip in `perturbation_battery`, `format_sensitivity`,
`cot_faithfulness`, `modality_ablation` or a `prompt_contrast` pair now includes
decoding noise, as it always did on the API backends. Measured on Qwen3.5-2B /
BBH causal judgement at T=0.6: an unchanged prompt asked again gave the labelled
answer 68 times in 128 (53%), the same for PASS and FAIL cases. For a
deterministic comparison deploy the model greedy (`RuntimeConfig.sampling`);
`perturbation_battery` also takes `gen_kwargs={"do_sample": False}`.

A model under test must be a `Model`: stages call `generate_batch` on it, so an
object that only has `generate` no longer works.

### Changed — run log schema v9

`model_call.batch_size` marks a call that was one input of a batch; its
`duration_sec` is that input's share of the batch's wall time, so the records
still sum to the time spent.

### Changed — the Claude judge defaults to `sonnet`

`ClaudeModel.DEFAULT_MODEL = "sonnet"` is the one place the default lives. The
benchmark CLI (`--judge-model` unset) and the judge auto-detection
(`DEFAULT_CLAUDE_CANDIDATES`) use it; the benchmark's `--judge-effort` default
goes from `high` to `medium`. Measured on prompts recorded from a real run: a
28k-character M3 review took 71-124 s on `claude-fable-5` and 5 s on `sonnet`; a
1.8k-character M4 yes/no took 17 s and 2 s. A 22-minute `qwen_loop_claude` run
spent about 20 of those minutes in judge stages. Pass `--judge-model` to choose
a larger model.

### Changed — `eval_agent` grouped into `loop/` and `runlog/`

The loop and its policies live in `evalrx.eval_agent.loop`, the run directory and
event log in `evalrx.eval_agent.runlog`. Top-level imports
(`from evalrx.eval_agent import VLDiagnoseLoop, RunContext, ...`) are unchanged;
deep imports move, with no aliases left behind:

| Was | Now |
|---|---|
| `evalrx.eval_agent.loop` | `evalrx.eval_agent.loop.diagnose` |
| `evalrx.eval_agent.policy` | `evalrx.eval_agent.loop.state` (`Policy`, `RunState`, `cycle_summary`), `evalrx.eval_agent.loop.fixed` (`FixedOrderPolicy`) |
| `evalrx.eval_agent.agentic` (and `.actions`, `.board`, `.tools`, `.policy`) | `evalrx.eval_agent.loop.judge` (same submodules) |
| `evalrx.eval_agent.loop_reports` | `evalrx.eval_agent.loop.report` |
| `evalrx.eval_agent.loop_fix` | `evalrx.eval_agent.loop.fix` |
| `evalrx.eval_agent.run_metadata` | `evalrx.eval_agent.loop.metadata` |
| `evalrx.eval_agent.run_context` | `evalrx.eval_agent.runlog.context` |
| `evalrx.eval_agent.run_logger` | `evalrx.eval_agent.runlog.logger` |
| `evalrx.eval_agent.run_log_entries` / `run_log_files` / `run_log_tracing` | `evalrx.eval_agent.runlog.entries` / `files` / `tracing` |
| `evalrx.eval_agent.log_schema` (+ `run_log.schema.json`) | `evalrx.eval_agent.runlog.schema` (schema file beside it) |
| `evalrx.eval_agent.narration` | `evalrx.eval_agent.runlog.narration` |
| `evalrx.eval_agent.model_instrumentation` | `evalrx.eval_agent.runlog.instrumentation` |
| `evalrx/eval_agent/RUN_LOGGER.md` | `evalrx/eval_agent/runlog/README.md` |

The stages leave the loop class. `evalrx.eval_agent.loop.stages.Stages` runs and
records M1 probe, explore, M2, M3, M4 and the held-out M4 pass
(`probe`, `explore`, `analyze`, `diagnose`, `test_hypotheses`, `test_on_holdout`,
`bridge_signals`) and holds the stage dependencies, never the loop.
`VLDiagnoseLoop.stages()` builds one from the loop's current settings for each
run, and a policy reaches them through `RunState.stages` (a new required
field). What outlives a run on the same loop — the explorer notes M3 and the fix
stage read, the default M3 agent, the token count — is one `StageMemory`
(was `loop._explore_context`, `loop._tokens_used`, and a `diagnosis_agent`
assigned on first use). The explore/confirm/test partition is the pure function
`evalrx.eval_agent.loop.partition.split_cases`. Removed from `VLDiagnoseLoop`:
`_do_m1`, `_do_explore`, `_do_m2`, `_do_m3`, `_do_m4`, `_m4_holdout_pass`,
`_bridge_signals`, `_explore_out_dir`, `_get_diagnosis_agent`, `_emit_m1`,
`_finalize_confirmatory_stats` (now `loop.stages.finalize_confirmatory_stats`),
`_strat_key`. The constructor is unchanged.

### Added — typed judge calls

`evalrx.agent_runtime.judge_call.ask_judge(judge, prompt, OutputModel, role=...)`
asks a judge for one pydantic object. PydanticAI runs the exchange: the
reply's first JSON value is validated, an invalid reply goes back to the
judge with the validation errors, and when the retry budget runs out
`JudgeOutputError` is raised (`JudgeCallError` when the judge itself fails).
Both carry every exchange for the log. Stages move onto it one by one and
drop their own parsers.

### Changed — Python 3.11 and two new core dependencies

`pydantic>=2.12` and `pydantic-ai-slim>=2.71,<3` are core dependencies, and
the package needs Python 3.11 (pydantic-ai does; Python 3.10 left upstream
support in October 2026). CI no longer tests 3.10.

### Changed — the agentic loop's decision is a typed answer

`decide` asks through `ask_judge` with an output model whose `tool` field only
admits registered tool names. Removed: `parse_action`, `ActionParseError`,
`ACTION_SCHEMA`, the `validate_json_shape` re-export from
`evalrx.eval_agent.agentic`, `ACTION_REPAIR_PROMPT`, and `decide(max_repairs=)`
(now `retries=`). Every decision exchange is logged with role `agent_decision`
and its attempt number; there is no separate `agent_decision_repair` role.

### Changed — M3 asks for typed hypotheses and a typed review

`DiagnosisAgent` asks for a `Proposal` (`hypotheses`: `hypothesis`,
`plain_statement`, `failure_mode` as a snake_case tag, `test`,
`expected_association`) and the critic for a `Review` (one keep/reject
decision per numbered hypothesis). The Markdown label parser and its
regexes, the format re-ask and the separate plain-language repair call are
gone: an invalid answer, or a plain statement that fails the jargon check,
goes back to the judge once with the reason. An empty proposal means "no
problem found" (was `NO_ISSUE`).

A proposal that is still invalid after its retry now raises `JudgeOutputError`
instead of being replaced by template hypotheses; the loop logs every
exchange and retries M3 or stops. The report marks such a run's M3 stage `failed`, with
the reason (`stage_detail.m3.error`), on the loop figure and the M3 page. A critic with no usable answer keeps the
hypotheses with `review_unavailable`, as a failed critic call did before.
All proposer attempts are logged as role `diagnosis_judge`; the
`diagnosis_format_repair` and `diagnosis_plain_language_repair` roles are gone.

### Changed — the remaining structured judge calls go through `ask_judge`

M5 fix proposals (`FixAgent`), failure-mode cluster naming and error signals
(`cluster_failures`), and held-out grading (`holdout_confirm`) ask through
`ask_judge`, so a reply in prose or code fences is read, and an invalid one is
sent back with the errors instead of being repeated blind or dropped. A
held-out judge that gives no valid answer now records `verdict="not_judged"`
with `judge_error`, not `not_testable`. Every fix-judge attempt is logged
(`FixRecorder.judge_exchanges`).

### Changed — M2 and case labeling ask for typed answers

`StatsAnalysisAgent`'s written analysis is a typed answer (`conclusion`,
`evidence_chain`, `qualitative`) instead of `CONCLUSION:`/`EVIDENCE_CHAIN:`
sections, and its tool selection only accepts catalog names (the free-text
scan for any tool name in the reply is gone). An analysis that is still
invalid after one retry keeps the deterministic report, with the reason in
`llm_fallback_reason` and the judge's last answer in `llm_raw`.
`CaseDiscoveryAgent`'s judge label is typed (`PASS`/`FAIL`/`UNKNOWN`, any
case); a judge with no valid label falls back to the expected-answer
rubric, as an `UNKNOWN` label did, instead of keyword-scanning the reply.

### Changed — `evalrx explore` hypotheses are a typed answer

`HypothesisAgent` (the hypotheses after `explore()`) asks through `ask_judge`
for `hypotheses` (`hypothesis`, `plain_statement`, `basis`, `test`); the
`HYPOTHESIS:`/`PLAIN:` parser, its trajectory de-duplication and
`PLAIN_REPAIR_PROMPT` are gone, and a jargon-laden plain statement goes back
once through the same retry. With a CLI coding agent as the backend, the
agent now writes its answer to `answer.json` (new
`evalrx.agent_runtime.judges.cli_agent.CliAgentJudge`) instead of the
hypotheses being scraped from its whole tool-call trajectory, where a draft
could be read as the answer.

### Changed — one way to run a CLI judge

`ClaudeModel`, `CodexModel` and `AgyModel` run through the providers'
`SubprocessRunner`: a timeout kills the CLI's whole process group (its worker
processes outlived a plain `subprocess.run` timeout), Claude runs in a
throwaway directory instead of the caller's, and a limit notice printed as an
answer raises for every provider, not only Claude.
A coding agent (`claude_code`, `codex`, ...) that ends its session on a
limit notice and writes no files now reports `error="account limit reached: ..."`
instead of no error and no files.

### Changed — one diagnosis loop; the judge-decided mode is a policy

`AgenticDiagnoseLoop` is gone. Pass `policy=JudgePolicy(judge, max_actions=...,
time_budget_sec=..., registry_factory=...)` to `VLDiagnoseLoop` for the same
judge-decided run; the loop's own `explorer` becomes the `explore_data` tool.
`run_start` records the loop as `JudgePolicy`. A custom `registry_factory`
still receives `(loop, run_state)`; the decision judge is `run_state.judge`
(was `loop.judge`).

The fixed M1→M4 cycle is a policy too, `FixedOrderPolicy`, and the default:
`loop.policy` is never `None`. A policy is any object with
`run(loop, data, timings) -> AutoDiagnoseReport`; `VLDiagnoseLoop.run` resets
the token count, calls it and logs `loop_end`. Both policies keep their
bookkeeping in one `evalrx.eval_agent.policy.RunState` (the agentic
`_RunState` is gone), and the `stopped_by` values are constants in
`loop_reports` (`STOPPED_BY_*`).

### Removed

- `create_sandbox`, `SandboxFactoryConfig`, `SandboxConfig`
  (`evalrx.agent_runtime.factory`): nothing called them, and the `docker` mode
  silently returned the subprocess sandbox. Use `ExperimentSandbox(workdir)`.
- `evalrx.agent_runtime.json_shape.validate_json_shape`: output models
  validate with pydantic.

### Fixed — a re-sampling probe ran greedy on a model deployed greedy

Since the local backends apply the deployed decoding (`RuntimeConfig.sampling`) to
every call, a benchmark cell with greedy Stage 0 deploys `do_sample=False`, and a call
that asked for `temperature=1.0` kept it: `self_consistency` and
`coverage_verification_gap` drew the greedy answer every time (Qwen3.5-2B on ChartQA's
machine questions: five identical samples on each of 112 cases, where 14 of the 32
measured before the backends changed had varied), so the triage's re-sampling check
never fired and M1 read every case as fully consistent. A call that names a temperature and no `do_sample` is now read by its
temperature alone (`backends.base.call_sampling`, used by `hf_local`, `jax_local` and
`vllm_offline`); a call that names neither keeps the deployed decoding.

### Added — a triage controller as an opt-in M1 (`--m1-policy triage_active`)

An alternative to the judge-selected M1, in `evalrx/eval_agent/triage/` (not
`evalrx/probing/`, the probe catalog the judge-driven M1 calls). The default
`--m1-policy judge` is unchanged; `docs/agentic_benchmark.md` describes a run.

After Stage 0 and the loop's own EXPLORE/CONFIRM split, a host-side controller
draws a matched, nested sample of FAIL cases and PASS controls from EXPLORE and
runs a fixed battery on it exactly as written (no backfill, no case cap, no
generated probes). Each FAIL case is put on routes by label-free checks: H (the
output or its grading is suspect), N (the answer ignores the media, tested with a
counterfactual swap), U (the answer moves under re-sampling and rewording), S (a
stable error: every check ran and none fired) and X (a check is missing). Answers
are compared under the task's own tolerance (`tasks.same_answer`), not graded
against gold, and every reading on a card compares FAIL with matched PASS cases
on the model's own answer.

The controller then decides one action at a time between doubling the sample
(up to `--triage-max-fail`, while a route's signal is uncertain or a cohort is
small) and the routes' follow-ups. `--triage-scheduler scored` (default) takes
the candidate with the highest value per cost, `U = q·[D + T + C − R]₊ / (c + ε)`,
and gives a share of the spending (`--triage-explore-share`) to steps the value
never takes; `rules` runs fixed rounds over the routes' layers instead. Steps
run in chunks (`--triage-chunk`) and are priced at their own measured cost, so
`--triage-budget-sec` / `--triage-budget-usd` are overshot by at most one chunk.
With `--triage-explanations judge` the chain's judge proposes competing
explanations per route, each with predictions code checks against the readings;
the conflicts between live explanations give the value its D.

Every action is recorded with why it ran, what it cost and whether its
measurement can be trusted (`<run>/probing/`: `selection_trace.jsonl`,
`cost_ledger.jsonl`, `observations/`, `triage_report*.{json,md}`). Outcomes are
typed (`ok`, `unsupported`, `failed`, `unfaithful`), never zeros; a rerun reads
finished actions back by content identity, which includes a hash of the
analyzer's code. M2–M5 do not run and the controller never sees CONFIRM.

`--triage-validate` freezes the issues a report supports (a route signal, or a
reading that differs between a route's FAIL cases and their controls) and
validates them once on cases the controller never saw: CONFIRM cases on media
EXPLORE does not contain, plus a validation-only pool
(`--triage-validation-source`, labelled by its own Stage 0 pass). Each issue is
tested on its claimed side at a Bonferroni-adjusted level and comes back
`supported`, `refuted`, `inconclusive` or `unavailable`; readings that go
together case by case are counted as one phenomenon. `--confirm-split-by media`
keeps all questions on one image on one side of the split, and
`python -m evalrx.benchmark.tasks.chartqa <dir> --exclude <manifest>` freezes
the ChartQA rows a pool left as such a validation pool.

### Added — closed-form intervals in `evalrx.stats.intervals`

`z_quantile` and `t_quantile` (two-sided, at any level; the t quantile inverts
the CDF, so a family-wise adjusted interval needs no table), `wilson_interval`,
`newcombe_interval` (a difference of two rates) and `within_group_spearman` (a
rank correlation taken inside groups, so a shift between the groups does not
count). Standard library only; the triage controller's verdicts use them.

### Added — provider usage and listed-price cost on API models

The gemini runtime sums the token counts every response reports, and
`APIModel.usage_counters()` exposes them with the request and retry counts.
`baseline.json` gains `api_usage` and `usd` for the Stage 0 pass; `usd` comes
from a dated price table (`models/backends/api/prices.py`: only prices read off
the provider's page; an unlisted model's cost is `None`, never a guess, and the
input part is an upper bound because implicit cache hits are not reported). The
gemini runtime merges per-call kwargs over its own sampling, so a re-sampling
probe gets its `temperature` there (the endpoint backend drops per-call kwargs).

### Fixed — a gradient pass keeps no graph through the media encoders; a case that does not fit is skipped

`hf_local` ran the whole model under autograd when `CaptureSpec(with_grad=True)`
was asked, so a vision tower's attention over a large image was kept for the
backward pass: on Qwen3.5-2B (24 full-attention vision layers, no window, a
16.7 MP pixel cap) a 918x1811 chart is 6400 patches and the process peaked at
75 GB, out of memory on an 80 GB card, where other images took 16-20 GB. The
decoder analyzers (`gradcam`, `generic_attention`, `attribution_patching`)
differentiate towards decoder activations only, so the media encoders now run
without a graph (`media_encoders_without_grad`, found by the towers' names and
the spec's audio hint; `CaptureSpec(media_grad=True)` keeps the old behaviour).
Readings are unchanged; the pixel cap is the model's own and stays. `gradcam`
and `generic_attention` also skip a case whose graph still does not fit
(`skip_reasons: out_of_memory`) instead of failing the batch.

### Changed — the batch-dependent analyzers run per case; seeded self-consistency

`embed_lens(reference=...)` and `patchscope(reference=...)` tell a case's own
question words from a fixed reference set's prompts (`embed_lens` also its
recurring words, from the reference's first `reference_media` distinct media,
cached on the model) instead of the batch; `tuned_lens(fit_cases=...)` fits
its translators on fixed cases (cached per fit set); `causal_trace` and
`attribution_patching` seed each case's noise from its content (prompt and
media) instead of its position in the batch. Without the new arguments the
lenses behave as before. `self_consistency(seed=0)` draws each case's samples
under torch's random state seeded from the seed and the case's content
(restored afterwards; `seed=None` keeps the global state): on Qwen3.5-0.8B
every case's samples at temperature 1.0 are identical whether the cases run in
chunks, in one batch or in reverse order, where before 7 of 64 route labels
changed between two runs that executed in a different order. A model that
samples on the provider's side is not affected. `self_consistency` asks one
`generate` call per sample rather than one batch, so a seeded case draws the
same samples whatever the backend's batch size.

### Added — `prompt_contrast(gen_kwargs=...)`

`prompt_contrast` takes per-call generation settings for every re-ask
(baseline included); without them it behaves as before (Qwen3.5-0.8B: every
reworded and threshold answer identical to the earlier run). A strategy
that asks for text before the answer adds `extra_words_*` and `complied_*`
readings (at least 5 more words than the re-asked question): Qwen3.5-0.8B
answers "No" straight away under a describe-first instruction (0/17 complied),
so its unchanged answers do not test the question; gemini-3.1-flash-lite
describes first (15/15).

### Fixed — logit margins compared an answer with its own other spelling

`build_margin` (every white-box analyzer's target: knockout, causal trace,
patchscope, gradcam, attribution and path patching, ...) compared the target
token with the strongest OTHER token. A BPE vocabulary holds `"Yes"`,
`" Yes"`, `"yes"` and `" yes"` as different ids, and a model can split one
answer across them: Qwen3.5-0.8B on POPE gives `" Yes"` 0.80 and `"Yes"` 0.20
on a correct case, so the gold `"Yes"` margin compared "Yes" with " Yes" and
came out negative (−1.375) on a correct answer; `target="prediction"` had the
same problem with its top-2. The comparison token is now the strongest token
outside the answer's surface forms (`answer_variants`: with or without a
leading space, lower-case or capitalised for answers longer than one
character, each confirmed by the decoder; without a decoder only the literal
form), the gold target is the form the clean run scores highest, and
`LogitMargin.variants` lists the forms. On that case the gold margin is now
+7.875 (" Yes" vs " No"). Patchscope sums the readout probability over the
forms and counts a layer as reading the answer when any form ranks first.
Knockout and other margins measured with a decoder-backed tokenizer before
this change are not comparable with new ones.

### Added — counterfactual swap donors (`modality_ablation(donor_rule="counterfactual")`)

An unchanged answer after a media swap is only evidence when the donor's
media should have changed it. On yes/no and few-option tasks a random donor
often leaves the correct answer unchanged (a random COCO image usually lacks
the object POPE asks about, so "No" stays right). The new rule first looks,
in `donor_pool` (default: the probed batch), for a case asking the identical
prompt about different-content media whose gold differs from the model's own
unablated answer (not from the case's gold: on a failed case those differ, and
a donor whose gold equals the wrong answer makes "unchanged" correct); that
gold is what a correct answer must become, recorded as
`ablation_<slot>_donor_expected`. Otherwise it falls back to the content rule
and records `ablation_<slot>_donor_kind="content"`. `n_counterfactual_<slot>`
counts the former. The default `donor_rule="content"` is unchanged.

### Changed — edit-free self-checks run on every analysed case and raise `FidelityError`

`attention_knockout`, `attention_sensitivity`, `attention_temperature` and
`generic_attention` used to check the attention tap (and, on hybrid stacks, the
media-absent linear re-run) on the first analysable case only, and the verdict
was cached on the model — so whether a whole batch was accepted depended on
which case came first. On Qwen3.5-0.8B in bf16 the tap differs from `sdpa` by
0.8–2.0% of the largest logit depending on the input, straddling the 1%
tolerance. A new `FidelityGate` (`analyzers/_internals/edits.py`) now checks
every analysed case before measuring it; the first failing case refuses the
whole batch with a `FidelityError` naming it. `tap_fidelity` reports the worst
case per mechanism, the number of argmax changes and every per-case check.
`check_fidelity` / `check_linear_fidelity` are no longer cached and
`check_fidelity` accepts the caller's native logits (`base=`) to save a
forward. Cost: one extra tapped forward per case (plus one linear re-run on a
hybrid stack). Under `sdpa` these analyzers will now usually refuse on
Qwen3.5; use `--attn-impl eager`, where the tap is exact. The refusal is a
`FidelityError` (a `RuntimeError` subclass carrying the check's `verdict`), also
raised by `require_fidelity` and `require_edit_fidelity`, so callers can tell an
untrustworthy edit from an ordinary failure without parsing the message.

### Fixed — `modality_ablation(mode="swap")` could swap in the same media

The donor was the first other case filling the slot, compared by case id only:
on POPE (two questions per image, adjacent rows) the first pair swapped the
same image back in, and every other case shared one donor. Donors are now the
next case in batch order whose media differs in content (file bytes or
pixels), each row records `ablation_<slot>_donor` and the compared answers, and
`n_drop_fallback_<slot>` counts cases that had to fall back to drop. `drop`
mode output is unchanged.

## [0.2.0] — 2026-11-14

### Changed — the run logger and its readers lose their "V2" names

There has been one run logger since 0.1.2, so its names no longer carry a
version. The old names are gone, with nothing forwarding to the new ones:

| was | is |
|---|---|
| `evalrx.eval_agent.run_logger_v2` | `evalrx.eval_agent.run_logger` |
| `RunLoggerV2` | `RunLogger` |
| `read_v2_events` | `read_run_events` |
| `write_v2_bundle` | `write_run_bundle` |
| `resolve_v2_root` | `resolve_run_root` |
| `evalrx/eval_agent/RUN_LOGGER_V2.md` | `RUN_LOGGER.md`, rewritten to describe the current design |

The Langfuse delivery queue's temp directory is `evalrx-outbox-<user>`.

### Changed — `run_logger.py` split by what each part does

`RunLogger` keeps routing, stamping and atomic writes. What each event
records moved to `run_log_entries` (one pure function per event), what lands
on disk beside the JSON to `run_log_files`, and the Langfuse mirror of each
event to `run_log_tracing`. The `log_*` methods, their signatures, the files
they write and the tracer calls they make are unchanged.

### Removed — reading runs written by earlier log versions

A run is read from its log: `run.json` and `M1..M5/log.json`, as the current
logger writes them. The readers for what earlier versions kept in files
beside the log are gone:

- `artifacts/c<N>_<analyzer>.result.json`, `fixes/*/result.json` and
  `outputs.jsonl`, `report/hypotheses.json`, `report/m4_results.json`,
  `prompts/`, `tools/`, `manifest.json`, and an `explore/` directory beside
  the logs of a loop run.
- The join against a benchmark data manifest that supplied case text for
  runs whose log did not carry the cases. With it go `--example-dir` on
  `evalrx report` / `evalrx publish-report` and the `example_dir` argument of
  `build_report_data`, `publish_report`, `export_static_report`,
  `RunContext.publish_report` and `VLDiagnoseLoop.publish_report`.

- What the report inferred for logs that did not record it: the partition
  of untagged case records (from the record order), a finished run from
  `loop_end` (a run is finished when it logged `run_end`), the repair
  numbering of contract payloads written before `ref`, and case text from
  `report/discovery_cases.json`.
- Layouts published before two renderer changes: the `OutcomeCard` component
  is no longer accepted, and elements without `props` are no longer patched
  on load.
- Events without the envelope the logger stamps. Events are ordered by
  `event_seq` (a log without it is not readable), and a `surgery` / `fix`
  event is told apart by its own `module`.
- M3's `agent_response` and `unparsed_proposals` in `stage_detail` (and the
  `UnparsedProposal` contract model): they were filled from a `prompts/`
  directory. The aggregate M4 example shown when a log kept no validation
  case, and M1 examples rebuilt for logs that recorded none, are gone too.
- The contract no longer maps the spellings `ebh` / `bh` (correction method)
  or `env` / `critic` (trajectory step role) onto the current ones.

A run logged by an earlier version is refused with a message that says so.
Re-run it to open it with this version.

### Fixed — report fields that still looked for files no run writes

- The Case Studio and M5's worked example show what the repair answered on
  each case again. They read `outputs.jsonl` from a trial folder that is gone
  by the time a run finishes; the fix event carries the same answers, and the
  report reads them from there.
- The header names the agent that drove the run ("Claude Code ·
  claude-opus-5"). It looked for a `manifest.json` beside the log; the
  `run_start` event records it.
- M2's rate comparison (failure rate with and without a signal) draws again:
  the two rates are on the analysis event, not in an `artifacts/` file.
- The case study's example case shows its gold answer and the model's
  baseline answer, read from the case record instead of
  `report/discovery_cases.json`.
- Each M4 verdict card shows its own test statistics. With several
  hypotheses, every card borrowed the last verdict's interval.
- A case with more than one media slot shows each file in its own slot. The
  report paired a case's inputs with the copies the logger made by position,
  in a different slot order than the logger wrote them, so an image-and-audio
  case had the two swapped. They are paired by file name.
- The Case Studio lists a multiple-choice case's options (`metadata.options`,
  else `metadata.choices`); the block was always empty. A case's label is its
  `metadata.category`, else the task kind, so it is no longer blank on
  datasets without categories.

Report data is version 23.

### Fixed — the pinned-M1 examples ran no analyzer on an audio model

`mmau_qwen2_audio`, `audiocaps_hallucination_qwen2_audio`,
`musicavqa_videollama2` and the three VLM examples keyed their pinned
analyzer list on `vlm` / `agent` / `llm` only. An audio model is routed as
`alm` or `avlm`, so it was handed an empty list and M1 ran nothing. They key
the list on every `ModelKind`.

### Changed — the explore agent's record shows for loop runs too

M2's full record now carries the explore agent's code, output and audit for a
diagnosis run as well, read from the files the logger inlines on the explore
event. It was filled only for standalone explore outputs.

### Removed — the first M2 tool layer; run log schema 8

`StatsToolAgent` (`evalrx.analysis.stats_tool_agent`: `scalar_summary` and
`per_case_signal_label_association`) ran beside the statistical tool layer
only to fill two report fields, `stats_tool_results` and `visualizations`.
Nothing read them: the M2 judge, M3, M4, the contract and the report all use
`stats_results` and `figures`.

- `StatsToolAgent`, `StatsAnalysisAgent(stats_tool_agent=...)`, and
  `StatsAnalysisReport.stats_tool_results` / `.visualizations` are removed.
  `enable_stats_tools` is unchanged: it gates the statistical tool layer.
- The `analysis` event no longer carries `stats_tool_results` or
  `visualizations`, so `RUN_LOG_SCHEMA_VERSION` is 8.

### Removed — names and code paths kept from earlier iterations

Each of these had a current replacement and stayed only so older code kept
working. They are gone, with no forwarding name left behind.

- `QwenLLM()` / `QwenVL()`: use `evalrx.load("<spec key>")` or a version
  factory such as `qwen2_5_7b_instruct()`.
- The model aliases `"qwen"` and `"qwen2.5-7b"` and `resolve_spec_key`: name a
  spec key (`evalrx.list_specs()`). An unknown key raises `KeyError`.
- `registry.models` and `register_model`: model identity lives in
  `evalrx.specs`.
- `PureQADataset` and `evalrx.datasets.pure_qa`: use `LLMQADataset`.
- `evalrx.stats.sample_subset` (use `stratified_subset`) and `ab_test` (use
  `compare`).
- A leading `call_` on `analysis:` in a config file is no longer stripped.
- `VLDiagnoseReport` (use `AutoDiagnoseReport`, the same class) and the
  report's `all_hypotheses` property (use `final_hypotheses`).
- `evalrx.reporting.langfuse_exporter`: import `export_to_langfuse_bundle` /
  `sync_to_langfuse_live` from `evalrx.observability`, or run
  `evalrx export-langfuse`.
- `evalrx.cli.serve_report` and the hidden `evalrx serve --no-audio` flag,
  which did nothing.
- The pre-0.1.2 module paths (`evalrx.models.backends.hf_local`,
  `.jax_local`, `.openai_compat`, `.gemini_compat`,
  `evalrx.models.blackbox.gemini`, `evalrx.models._discover`,
  `evalrx.models.inference`, `evalrx.models.jax*`): import from
  `evalrx.models.backends.{hf,jax,api}`.
- `AutoDiagnoseReport.final_results` (always empty) and `final_analysis`
  (a mirror of `final_stats_report`).
- `Trial.write_record` / `Trial.write_result`, `RUN_LOGGER_V2_VERSION`,
  `HFLocalModel._vcd_next_token_logits`, and the `_resolve_image` /
  `_resolve_audio` names in `backends.hf.model` (use
  `evalrx.models._media`): nothing called them.
- The held-out M4 probe no longer retries without `analyzers=` when a probe
  agent raises `TypeError`.
- The report server no longer looks for case media in a `data/` folder beside
  the run. The logger copies each case's media into the run's `media/`, and
  the report serves that copy.
- `run_fix` calls its fix agent with `FixAgent`'s signature. It used to
  inspect the agent and pass only the keywords it accepted, skip `recommend`
  and `no_fix_recommendation` when they were missing, and hand back whatever
  object `propose_and_validate` returned. A replacement agent now needs the
  members listed under "A replacement fix agent" in `docs/stage_io.md` and
  must return a `FixOutcome`; one that does not fails at the call instead of
  running a tier ladder that ignores the tier.
- `DiagnosisAgent.diagnose` takes the M2 report only. It no longer wraps a
  bare `{analyzer: Result}` dict, and its `model_name` argument (used only for
  that dict) is gone: pass `AnalysisModule().analyze(results, model_name)`.
- `RunLogger.inline_text_artifacts` and `.preserve_full_model_io`. Both were
  always true: they let a producer ask which logger it had, and there is one.
  With them go the branches for the other answer, in which a model call's
  text was cut at 8000 characters and a coded repair's prompt and code were
  written as files in its trial folder, and the checks for whether the
  logger has `log_model_exchange`. A stage records its model calls whenever
  it has a run logger.
- `rejected_tools` in the multiplicity report (`fdr_correct`,
  `StatsAnalysisReport.corrected_rejections`, `FusedReport.adjudication`):
  read `rejected_result_keys`. A tool name stood for every result of that
  tool, so one surviving signal marked all of `signal_label_assoc` as
  surviving. M2's evidence chain, which M3 reads, now lists the surviving
  results by key and names the correction that was applied (BH, e-BH or
  mixed) instead of always saying e-BH.
- `evalrx.analysis.default_plan` and `AnalysisPlanItem.as_legacy_tuple`: call
  `plan_stats_input`, which returns the `AnalysisPlanItem`s (`.tool`,
  `.config`, `.rationale`) the tuples were made from.
- `compile_diagnostic_report` with `DiagnosticReport`, `Claim`, `Evidence`
  and `ReportStep` (exported from `evalrx.reporting` and `evalrx.analysis`),
  `evalrx.reporting.stages` (`STAGE_SPECS`, `StageSpec`,
  `stage_specs_as_dicts`), `evalrx.viz.prompts` and `evalrx.viz.schema`: they
  fed the dashboard server this release removes, and nothing else read them.
  The report's opening summary (`compile_reader_report`) is unchanged.
- `evalrx.eval_agent.iter_log_errors` (it validated a `run_log.jsonl`, which
  no logger writes; use `validate_event` per event), and the schema entries
  for fields only the flat logger wrote: `judge_io`, `model_calls_path`,
  `code_paths`, `output_paths`, `record`.

### Added — follow a run while it is written

`evalrx serve` on a run still in progress follows it: the top bar says "run in
progress" and the report on screen is replaced in place each time the run logs
something (server-sent events on `/api/runs/{id}/live`), until the run ends.
A run that goes quiet without ending says so, with how long it has been quiet,
instead of "report complete". The report carries `setting.finished` and
`setting.last_event_at`, so an export of an unfinished run says the same.

### Changed — the run log records when a run ends: `run_end`

`RunLogger.close()` writes a `run_end` event, the run-level completion
signal. `loop_end` ends M1–M4 only (M5 and the fix step log after it), which
is why it could not serve. A run whose log has no `run_end` is read as
unfinished. The new event type made the log schema 7; the removal of two
`analysis` fields (above) makes it 8.

### Added — compare two runs in `evalrx serve`

**Compare** in the report's top bar opens the run beside another one the
server lists (`#/compare/<id>`): metrics and stage outcomes side by side, and
the shared cases (joined by id) that passed in one run and failed in the
other, each linking into the case studio.

### Changed — the package type-checks, and CI enforces it

`mypy evalrx` reports no errors (it reported 672) and now runs in CI. Most of
the work was declarations: analyzers declare the hyper-parameters
`Analyzer.__init__` stores with `setattr`, the HF backend mixins declare the
host attributes they use, and stages type their judge as the new
`evalrx.core.model.Judge` protocol (`capabilities` + `generate`), which every
`Model` and the CLI judges in `agent_runtime.judges` satisfy. Two real bugs it
found are listed under Fixed. `CapabilityError.missing` accepts any set.

### Fixed — Docker-routed analyzers crashed on cases without a label

`ProbeAgent(use_docker=True)` rebuilt each case inside the container with
`label=None` when the case had no usable label, so anything that serialised
the case (`FailureCase.to_dict()`) raised `AttributeError`. Such cases are
now `Label.UNKNOWN`, the field's own default.

### Fixed — `ReportData.repairs` carried the per-case repair outcomes

`build_report_data` reused the name `repairs` for M5's per-case outcomes, so
the report's `repairs` list (`[{id, fixed, title, effect, fixed_cases,
broken_cases}]`) was replaced by a `case id → outcome` dict, and the loop
figure, which reads `repairs[0]`, never showed the repair. The list is back;
the per-case outcomes still reach each case as `case.repair`. Its counts now
come from the same M5 result as the "Cases repaired" tile (the confirmation,
or the strongest scored candidate when none was certified); read from the fix
event alone they said "0 fixed" beside a tile of 3.

### Added — validation report for the published weight edit on Qwen3.5-0.8B

`docs/validation/astra_p50c_20261115.md` records the structure read-out, the
teacher-forced audit, the generation-level repair through the L4 fix path, and
the attempt to derive the edit from a loop contrast, with their limits. The
README gains sections on probe tools and weight edits.

### Added — generation-level check of a weight edit

`tools/generate_astra_edit_qwen35.py` runs the published p50c edit through the
L4 fix path on GSM8K: baseline, edit and random-direction control are each
generated (thinking on, the original sampling settings, batched and cached per
weight state), validated with the paired test, and summarised by whether the
model left its thinking block, stopped on its own, ended in a loop, and was
correct. `--timing-only` checks that padded batching is exact on the
architecture and prints a time estimate.

### Added — deriving and comparing weight edits along a generation

`continuation_contrast_edit` derives a rank-one edit from the contrast between
positions inside a repeated stretch and positions outside one, along recorded
generations; `collect_continuation_stats` and `rank_columns` expose the group
means and per-neuron signals. `fit_rank_one` re-expresses any edit as the
rank-one rule that reproduces it (so it can be scaled), and `edit_agreement`
compares two edits by direction and neuron overlap. `contrast_edit` and the new
function share one core, `edit_from_stats`. `tools/recover_astra_edit_qwen35.py`
runs the comparison against the published p50c edit.

### Added — weight-edit audit along a generation

`weight_edit_continuation_audit` follows a weight edit along recorded
generations (`case.observed`), teacher-forced, and reports the change in
next-token NLL and the KL from the unedited model separately for positions
inside a repeated stretch and outside one, beside the random-direction,
random-neuron and steering controls. `tools/check_astra_edit_qwen35.py` and
`tools/audit_astra_edit_qwen35.py` run the structure check and this audit for
the published p50c edit on Qwen3.5-0.8B.

### Added — probe tools (`evalrx.probing`)

Every registered analyzer is described as a tool: family, the question it
answers, access level, cost hint, JSON-schema arguments, and its availability
on a given model and batch with every reason it cannot run
(`describe_probes`, modelled on VLMProbe's `Prober.describe()`).
`ProbeRouter` ranks runnable probes for failure modes, families and access;
`ProbeToolbox.call(name, params)` runs one with schema-checked arguments and
`.tools()` returns `evalrx.core.tool.Tool` objects.

The agentic loop gains `list_probes` and `run_probe` accepts `name` + `params`
(or `probes: [...]`). Named calls run exactly the named probes, add to the
evidence gathered so far, and are rejected before any model work when the
arguments or the probe do not fit. `ProbeAgent.probe` takes `analyzer_params`
and `exact`; a pinned re-run replays the arguments of the named call.
`run_probe` with no arguments is unchanged and still limited to 3 calls per
run; the tool's overall cap is 6 to leave room for named calls.

### Added — weight-space programming (`evalrx.wsp`)

Direct, training-free weight edits: `TensorEdit` / `WeightEdit` (rank-one rule
`w' = w - alpha u (u^T w)`, low-rank, dense delta, sparse overwrite), `applied()`
(writes the edit and restores the exact weights, also on error), controls
(`random_direction`, `random_columns`), `edit_structure`, `contrast_edit`
(an edit derived from failing vs passing cases), and a reader for the edit
files published with *Sparks of Weight-Space Programming*.

New analyzers `weight_edit_structure` and `weight_edit_audit` (the edit beside
random-direction, random-neuron and steering controls). New opt-in L4 repair
candidate `rank_one_weight_edit` via `FixAgent(weight_edit=...)`, validated by
the existing paired test and recorded with a matched control. See
`docs/wsp_and_probe_tools.md`, including what has not been checked yet.

### Fixed — delta-rule relevance on transformers 5.23

transformers 5.23 moved the grouped query/key head expansion of Qwen3-Next /
Qwen3.5's `torch_chunk_gated_delta_rule` inside the kernel, so its `key` can
now carry fewer heads than its values. The delta-rule mixing matrix was sized
from `key` and failed with a shape mismatch (generic attention relevance and
the delta-rule tap on hybrid models); it is now sized from the value heads.
Verified on transformers 4.57.3, 5.20.2 and 5.23.0.

### Removed — the legacy loop's run-directory infrastructure (breaking)

Only `AutoDiagnoseLoop` used these, and nothing else reaches them:
`evalrx.eval_agent.checkpoint` (checkpoint/heartbeat files),
`evalrx.eval_agent.evolution` (`EvolutionStore`, `LessonEntry`,
`extract_lessons`) and `evalrx.eval_agent.git_manager`
(`ExperimentGitManager`). A run's output directory is `RunContext`'s.

### Removed — the legacy `AutoDiagnoseLoop` / `SelfEvolveLoop` and the A/B orchestrator (breaking)

`VLDiagnoseLoop` (and `AgenticDiagnoseLoop`) are the diagnosis loops. Removed,
with everything only they used:

- `evalrx.eval_agent.legacy`: `AutoDiagnoseLoop` (the pre-2026-06 M1→M2→M3→M5
  sweep) and `SelfEvolveLoop`. Lost with `AutoDiagnoseLoop`: `run_dir`
  checkpoints, heartbeat and `AutoDiagnoseLoop.resume()`, automatic lesson
  recording, and the per-run git branch. Use `VLDiagnoseLoop(model, protocol,
  ...)`; inject a `SurgeryAgent` with `surgery_agent=` and run it after the
  loop with `loop.run_m5(report, cases)`.
- `evalrx.eval_agent.orchestrator` (`EvalOrchestrator`) and what only it used:
  `ab_runner` (`ABRunner`, `ABResult`), `preregister` (`DataSplit`, `Split`,
  `PreregisteredHypothesis`, `PreregistrationLog`) and `report`
  (`DiagnosticReport`). For a paired comparison use `evalrx.stats.compare`.
- `evalrx.eval_agent._tools`, whose one live function `SurgeryAgent`'s
  parameter sweep now calls directly.

`AutoDiagnoseReport` stays: both loops return it. Its `final_results` field is
now always empty (only `AutoDiagnoseLoop` filled it). The docs' examples use
`VLDiagnoseLoop`, and the quickstart's pre-registered A/B section is gone.

### Removed — `evalrx.eval_agent.cli_agent` and `.cli_skills` (breaking)

The two modules only re-exported `evalrx.agent_runtime`. Import from there:
`CliAgentConfig`, `CliAgentResult`, `create_cli_agent`, `AgyModel`,
`ClaudeModel`, `CodexModel` from `evalrx.agent_runtime`; the provider classes
from `evalrx.agent_runtime.providers.<name>`; `SkillInstaller` /
`CodexSkillInstaller` from `evalrx.agent_runtime.skills.installer`.
`evalrx.eval_agent` still exports `CliAgentConfig`, `CliAgentResult` and
`create_cli_agent`.

### Removed — the `dashboard` report server and the legacy static report (breaking)

Run reports have one UI: the React report (`evalrx serve` / `evalrx report` /
`evalrx publish-report`), for loop runs and explore outputs alike.

- `evalrx dashboard` and `evalrx.analysis.dashboard` are removed: the
  standard-library server that served the legacy static `report.html`, and the
  `load_run` / `load_case_studies` / `load_loop_story` loaders, which nothing
  outside their tests used. Use `evalrx serve <run dir>` for a run.
- `evalrx.reporting.html_report` (`build_html_report`, `generate_html_report`,
  `embed_figures`, `embed_media`, and the `evalrx.reporting.build_html_report`
  export) is removed. An explore output (`evalrx explore`, `evalrx
  run-codebase`, a fused run) is now read as its own report: M2 and M3 show
  as completed, the question and data come from its `exploratory_report.json`
  (or `fused_report.json`), and the header counts patterns, charts and
  proposed causes instead of cases. M2's full record carries what the legacy
  page showed of the explore agent, for loop runs too: the analysis code it
  ran, what it printed, its audit, and its trajectory (cut at 200 000
  characters; the run directory keeps the whole file). `evalrx serve <explore out>` works on it,
  and the `report.html` these commands write is the React report's portable
  export (`evalrx.reporting.static_export.write_report`). A source checkout
  must build the renderer (`npm run build` in `evalrx/reporting/web`) for that
  file; without it the run finishes and says why the file was not written.
  The example images that run an explore step build the renderer in a Node
  stage, and no longer ask for the `dashboard` extra, which no longer exists.
- `evalrx explore`, `evalrx run-codebase` and `evalrx-explore`:
  `--serve-report` opens the written `report.html` in a browser instead of starting a server;
  the deprecated `--dashboard` alias and `--port` are removed (`evalrx-explore`
  had `--dashboard`, now `--serve-report`). The `run_explore` /
  `run_codebase_cli` keywords `dashboard` / `dashboard_port` become
  `open_report`.
- Removed with them, as nothing else used them: `evalrx.analysis.case_studio`,
  and the old workbench view models `evalrx.analysis.run_view` and
  `evalrx.analysis.stage_views`.
- The `deco_hallu` example's scripts open each phase's run with `evalrx serve`
  (`--dashboard` → `--serve`; `run_fused.py --serve-report` writes and opens the
  static report of its explore-shaped output). The example READMEs no longer
  claim the report merges several log directories — it never did.

### Changed — the report server's API is scoped by run (breaking)

`evalrx serve` kept one global "current run": opening another run from the
runs panel or an upload replaced it for every tab. The server now keeps no
current run; every report request names one:
`/api/runs/{run_id}/report`, `/stages/{stage_id}`, `/cases`,
`/cases/{case_id}`, `/debug`, `/media/{media_id}` and `/artifact?path=…`.
`/api/report`, `/api/stages/…`, `/api/cases…`, `/api/debug`, `/api/media/…`
and `/api/artifact` are removed. `/api/session` now returns
`{"run": {"id", "label", "root"} | null, "accepts_upload"}` (the run the
server was started on), and `POST /api/runs/{run_id}/open` and
`POST /api/upload` return the run's `id`, `label` and `root` beside its
report, as does `GET /api/runs/{run_id}/report`. Run ids are issued only by
the server itself (its start-up run, a runs listing, an upload), as before.
`ReportSession` is replaced by `RunRegistry`. The UI keeps the id of the run
on screen in the URL hash (`?run=<id>`), so a reload or a shared link reopens
that run; an id the server does not know (after a restart) falls back to its
start-up run.

### Changed — the report UI keeps its place in the URL

The view on screen is now the URL hash (`#/evidence/m3`, `#/evidence/m3/full`,
`#/cases/<id>?split=…`, `#/debug`), so a refresh keeps the reader on the same
stage or case, a copied link opens it, and Back returns to the previous view.
This works the same in a portable export opened from disk. Moving between
stages, cases or partitions within a view replaces the history entry rather
than adding one.

### Added — `ReportData.stage_detail` has a contract type

The per-stage record the report UI's full-record views read is now declared
in `evalrx.contract.stage_detail` (`StageDetail` and one model per stage),
exported as `docs/contract/report.StageDetail.schema.json` and generated into
`contract.d.ts`, so the UI reads it through typed views instead of `any`.
The report compiler builds it as before, now one function per stage, and its
output is unchanged; a test validates real and synthetic reports against the
models, so a key the compiler adds without declaring it fails there.

### Fixed — the text-LLM benchmark tasks work from an installed package

`evalrx.benchmark.tasks.llm` used to load its slice definitions at run time
from `examples/dataset_selection` (by file path, or
`EVALRX_DATASET_SELECTION_DIR`), so the nine LLM tasks failed with
`FileNotFoundError` outside a repo checkout. The definitions now ship in the
package, as `evalrx.benchmark.tasks.llm`:

- `specs` — `Spec`, the nine slice specs (`SPECS`, keyed by task name), and
  the adapters/graders they use (`plain_adapter`, `mc_adapter`,
  `bbh_adapter`, `cruxeval_adapter`, `grade_latex`, ...).
- `catalog` — `Entry`, `CATALOG`, `BY_NAME`, `get`, `acquisition`. `get`
  raises `KeyError` for an unknown name (it used to raise `SystemExit`).
- `fetch` — `fetch_rows`, `fetch_rows_hub`, `parse_where`. `requests` and HF
  `datasets` are imported on use, so importing the task registry needs
  neither.

`llm.catalog()`, `llm.dataset_selection_dir()` and
`EVALRX_DATASET_SELECTION_DIR` are removed. Manifests, grades and protocols
are unchanged. In `examples/dataset_selection`, `band_locate.py` keeps the
survey's other candidates and reuses the library specs; `datasets.py` is now
only the catalog CLI plus the 2B probe records; the benchmark image no longer
copies `examples/dataset_selection`.

### Changed — `run_fix` orchestration moved to `evalrx.eval_agent.loop_fix`

The fix-stage helpers behind `VLDiagnoseLoop.run_fix` / `run_m5` (target
selection, tier ladder, EXPLORE→CONFIRM) moved from `loop.py` to
`loop_fix.py`, unchanged. `VLDiagnoseLoop`'s methods are unchanged. Their
log lines now come from the `evalrx.eval_agent.loop_fix` logger.

### Changed — the run reader moved to `evalrx.reporting.run_data`

`extract_run_data` (and the run-layout helpers it uses) moved from
`evalrx.reporting.html_report` to `evalrx.reporting.run_data`. It is the
reader behind the report and the Langfuse bundle export. Import
`extract_run_data` from `evalrx.reporting.run_data`; `html_report` itself is
gone (see the removal above).

The reader is one function per stage now, and the analyzer glossary and the
M1 results live in `evalrx.reporting.run_probes`.

### Changed — FixAgent split into the `stages/fix/` package

`stages/fix_agent.py` (3,952 lines, one 3,200-line class) is now an
orchestrator over modules that each own one job and its state, and all fix
modules live in one subpackage, `evalrx.eval_agent.stages.fix`:
`agent` (`FixAgent`), `types` (data model), `proposal` (`FixProposer`;
conditional and floor/pre-registered built-ins as the
`CONDITIONAL_DEFAULTS` / `BUILTIN_SPECS` tables), `codegen`
(`PipelineCoder`), `validation` (`CandidateValidator`, `Baseline`;
execution dispatched by candidate kind), `verdict` (verdicts, e-BH,
recommendations), `recorder` (run-log writes), `descriptions`, plus the
existing `tiers`, `tools`, `pipeline`, `internals` and `repair_catalog`.

Module paths changed: `evalrx.eval_agent.stages.fix_<name>` is now
`evalrx.eval_agent.stages.fix.<name>`, and `stages.repair_catalog` is
`stages.fix.repair_catalog`. No aliases are kept at the old paths;
`from evalrx.eval_agent import FixAgent, FixTier, ...` is unchanged.

The `FixAgent` constructor, `propose_and_validate`, `validate_candidate` and
its public attributes are unchanged; `FixAgent.alpha`,
`FixAgent.recommend()` and `FixAgent.no_fix_recommendation()` are now public,
and the loop no longer reaches into `FixAgent` private methods. A custom fix
agent passed to the loop now needs an `alpha` attribute, and its
`recommend`/`no_fix_recommendation` (no leading underscore) are what the loop
calls; `_ebh_survivors`/`_refine_signal` overrides are no longer used. Code
that imported private helpers from `fix_agent` must import them from their
new modules.

### Changed — the fix loop no longer writes to the fix agent

`VLDiagnoseLoop.run_fix` used to reconfigure its `FixAgent` between tier
rungs by assigning `max_tier`, `min_tier`, `run_logger` and
`max_validation_cases`, restoring them inconsistently afterwards. It now
passes everything per call: `propose_and_validate(..., max_tier=, min_tier=,
record=False)`, and `recommend()` / `no_fix_recommendation()` take the run's
ceiling as `max_tier=`. `validate_candidate` always scores the whole batch
(`max_validation_cases` is a search budget; every in-repo caller already
confirmed uncapped). Proposals, validations, run-log events and outcomes are
unchanged. Visible differences:

- After `run_fix(max_tier=...)` or an `auto_escalate` run, the agent keeps
  its configured `max_tier`; it used to keep the requested or last-tried
  tier, which leaked into the next `run_fix` call.
- A replacement fix agent is called with these keywords and must return a
  `FixOutcome`: see "A replacement fix agent" in `docs/stage_io.md`. One
  whose `propose_and_validate` cannot take `max_tier` / `min_tier` /
  `record` raises `TypeError` at the call, instead of running every rung at
  its own tier.

### Fixed — the Langfuse outbox on multi-user hosts

The Langfuse outbox lived in a single shared `/tmp/evalrx-v2-outbox`, owned by
whichever user created it first; every other user's run then failed with
`sqlite3.OperationalError: unable to open database file`. The directory is
now per user.

### Fixed — hybrid analyzer compatibility with Transformers 5

Recognize Qwen3.5 / Qwen3-Next linear-attention mixers when Transformers calls
`torch_chunk_gated_delta_rule` at module scope instead of storing a kernel on
each instance. Gradient relevance now taps that call during the target mixer's
forward, restores it on exit or error, and retains the older instance-kernel
path. Regression tests check native logits and gradients, per-layer relevance,
model isolation, and cleanup after a failed forward.

### Added — write-side white-box analyzers (knockout, causal trace, gradients, head attribution)

Four registered stubs are now native implementations, plus three new
analyzers. All explain the next-token logit margin at the end of the prompt
(`target="prediction"`: clean top-1 vs top-2, label-free; or `"gold"`) and emit
`per_case` columns for M2:

- `attention_knockout` (new, `patching/`) — cut text→media attention in all
  layers and per third of the stack (Geva et al. 2023).
- `attention_sensitivity` (new, `patching/`) — rescale text→media attention
  (×0.5 / ×2, renormalised) and report the margin's slope; negative = more
  looking weakens the answer (PAI-style repair signal).
- `causal_trace` (was a stub) — Meng-style corruption of the media tokens
  (noise, incl. Qwen3-VL DeepStack injections; or a same-size gray image) and
  per-layer restoration at the media tokens and at the answer position.
- `gradcam` (was a stub) — Grad-CAM over the decoder's image tokens at a
  fractional depth, mapped onto the patch grid with photo overlays.
- `generic_attention` (was a stub) — Chefer et al. 2021 relevance, propagated
  as one row from the top layer down.
- `head_attribution` (new, `lens/`) — direct logit attribution per attention
  head with the final norm frozen at the clean run.
- `tuned_lens` (was a stub) — per-layer affine translators fit label-free to the
  model's own final distribution; cached per model, optional save/load.

`attention` and `attention_sink` now run over the batch (`max_cases`) and emit
`per_case` columns (`media_mass_mid`, `sink_mass_mean`, …) instead of reading
only the first case.

Plumbing lives in `evalrx/analyzers/_internals/`: an attention function
registered with transformers' `AttentionInterface` (plus the matching mask
function — without it transformers builds no causal mask) that reproduces eager
attention and can block / reweight / record it, verified once per model to
engage on every layer and reproduce the native logits; decoder-layer pre-hooks
for reading/replacing the residual stream; per-head output capture.
Attention-editing analyzers refuse latent attention (hybrid stacks: see below).

### Added — the write-side analyzers run on hybrid stacks (Qwen3.5 / Qwen3-Next)

Qwen3.5 interleaves softmax attention with gated-delta-rule (GatedDeltaNet)
layers that have no attention matrix; the analyzers used to refuse it. New
`_internals/linear_mix.py` covers those layers with the module's own code:

- media edits (`attention_knockout`, `attention_sensitivity`) re-run a linear
  layer on the sequence WITHOUT the media tokens and blend its output at the
  text positions (`w = 0` = knockout); `_internals/edits.py` applies the tap
  and this re-run together, and checks both once per model (the re-run must
  reproduce the outputs before the first media token);
- `generic_attention` materialises each linear layer's token-mixing matrix
  (the delta rule is linear in its values: `o = A·v`) and uses
  `∇A = (∂y/∂o) vᵀ` in Chefer's rule;
- `head_attribution` attributes the linear layers' value heads too
  (`dla_linear_share`, `layer_kinds`, `heads_per_layer`).

`causal_trace`, `gradcam` and `tuned_lens` were already architecture-agnostic.
Verified on Qwen3.5-2B (transformers 5.14): tap 6/6 softmax layers exact,
re-run 18/18 linear layers within 0.24% (bf16). Tests: a tiny Qwen3-Next
(transformers ≥ 4.57) and a tiny Qwen3.5 VLM (transformers 5).

### Added — `attribution_patching`: causal tracing of single tokens, from gradients

New `patching/attribution_patching` estimates the effect of restoring each
single token at each layer — `causal_trace`'s residual-stream site, corruptions
and noise draws — as `(h_clean − h_corrupt) · ∂margin/∂h`, with the gradient
averaged along the corrupt → clean media path (EAP-IG, `ig_steps=5`;
`ig_steps=1` = plain attribution patching, `direction="denoise" | "noise"`).
It reports the answer position's share of the media's effect per layer
(`ap_last_rise_frac`, `ap_last_share_mid`) and the strongest single relay token
(`ap_relay_token`, `ap_relay_share`, `ap_relay_depth_frac`), with a
cross-case tally of relay tokens.

- Each case is checked against exact patches of the sites it reports (the last
  position at `n_verify` layers, the relay token at its peak). Cases whose mean
  gap exceeds `verify_tol` (0.25) are flagged `ap_verified=False` and kept out
  of the aggregates.
- Measured on Qwen3-VL-2B and Qwen3.5-2B (8 deco_pope cases): the media tokens'
  joint patch is not additive, and the sum of their gradient estimates does not
  track it (r < 0.4 under every setting), so it is not reported. Single-token
  estimates do track the exact patch where corrupting the media lowers the
  margin (last position r 0.92–0.96), and fail where it makes the model more
  confident (a saturated margin). With the shipped defaults, 2/6 (Qwen3-VL) and
  4/6 (Qwen3.5) traced cases pass their own check; 19 s / 55 s per 8 cases.
- `causal_trace`: the corrupted-variant construction is now
  `corrupted_variants`, shared with the new analyzer (behaviour unchanged; the
  exact checks reproduce `causal_trace`'s numbers digit for digit).
- `_internals/residual.py`: `keep_grad` also works with frozen weights (the
  captured state becomes a leaf).

### Added — `attention_temperature` and `embed_lens`

- `patching/attention_temperature`: divides the pre-softmax scores of the text
  after the media by a temperature (`sharp` 0.5 / `flat` 2.0, by band) and
  reports the margin's slope in log T. Default `scope="within"` tempers only the
  media keys and keeps each row's total media weight — the model looks at the
  image as much as before, only more focused or more spread out (FOCUS; the
  AMOUNT is `attention_sensitivity`'s). `scope="all"` is plain temperature.
  New tap edit kinds `temp` / `temp_within` (`attn_tap.temperature`), exact to
  float precision (tested: `T=1` no-op, media mass kept, `p^(1/T)` inside,
  `softmax(s/T)`). Softmax layers only: on Qwen3.5 6 of 24 layers are edited.
- `lens/embed_lens` (Fan et al., CVPR 2026): each media token at the decoder
  input, read through its nearest input-embedding words (cosine). Tokens are
  split into recurring (nearest word shared across ≥ `recurring_frac` of the
  batch's images), high-norm (≥ `norm_ratio` × the image's median) and specific
  — the paper's sink / dead / alive, inferred from the batch's DISTINCT images
  instead of checkpoint-specific ids — and each prompt content word gets the
  best cosine any media token reaches to it (grounding). `layer` reads any
  depth (default 0, the decoder input, as in the paper).
- Measured on Qwen3.5-0.8B (POPE adversarial):
  - `attention_temperature` (16 cases; tap exact; within-media mean slope
    +0.33, no flips; plain temperature flips 19% when flattened).
  - `embed_lens` (100 cases): at the input Qwen3.5's image tokens are not in
    vocabulary space — best cosine 0.15, 90% recurring (space, digits,
    `<|endoftext|>`), the queried object's word no closer when present
    (AUROC 0.47). At `layer=0.9` 87% are image-specific (rocky, snow, wooden,
    buses, ...) and object grounding reaches AUROC 0.76 (0.82 at the last layer).
- Routing: `attention_temperature` after `attention_sensitivity` and under
  `attention_sink` / `insufficient_visual_attention` / `mislocalized_attention`;
  `embed_lens` after the gradient maps and under `attention_sink` /
  `visual_information_loss` / `grounding_error`.

### Added — `path_patching` and `patchscope`

- `patching/path_patching` (Wang et al., IOI): which heads carry the media's
  effect directly to the answer. One head's output from the media-corrupted run
  (`causal_trace`'s corruptions), every other token-mixing head frozen at its
  clean output (the value heads of linear-attention layers included), MLPs and
  norms recomputed. Heads are screened by direct logit attribution of their
  media-dependent output and the `top_k` (8) patched exactly; per case the top
  direct-path head, the joint direct / total share of the top-k, the screen's
  rank agreement and (hybrids) the linear-attention share; across cases the
  recurring heads. Patching every head at once reproduces the full effect at the
  answer position — tested as an identity, on hybrids too.
- `lens/patchscope` (Ghandeharioun et al.): each layer's residual at the answer
  position is patched into a token-identity prompt at the same layer and decoded
  by the model: the depth where the answer first ranks first, its peak, and
  `ps_late_drop` (peak minus the output probability; with `target="gold"`, a
  right answer formed then suppressed). `media_layers > 0` also decodes every
  image / audio token into a word ("what it sees").
- Shared plumbing: `_internals/heads.mixer_hooks` (read / overwrite every
  head's output at every position), `heads.readout_direction` (the frozen-norm
  margin direction, now also used by `head_attribution`),
  `residual.batched_patch` (a different residual patch per batch row).
- Measured on Qwen3.5-0.8B (16 POPE-adversarial cases): the screen ranks heads
  like the exact patch (Spearman 0.86); the direct carriers recur in the last
  two layers (`L23.H6` +0.33 of the effect in 8 cases; `L23.H0` −0.24 in 10 —
  it consistently works against the image's effect). Patchscope's top-1 matches
  the model's answer from layer 18 in 14/16 cases; the logit lens only at the
  last layer, 6/16. Image tokens decode to scene words ("snow", "board",
  "skiing", "slope" for a snowboarding photo).
- New spec `qwen3.5-0.8b-vl` (same 24-layer hybrid layout as the 2B; the fast
  real-model check).
- Routing: `path_patching` after `attribution_patching` in the image / audio /
  video lists and under `answer_head_conflict` / `visual_information_loss`;
  `patchscope` after `tuned_lens` in the text list and under `late_suppression`,
  `premature_layer_divergence`, `logit_lens`.

### Changed — routing reaches the white-box analyzers

`StrategyProbe` ranks the new analyzers for white-box image / audio / video
runs (`attention_knockout` right after `modality_ablation`), and M3 failure
modes promote them: `language_prior_bias` and `hallucination` now include the
media interventions, and new tags `visual_neglect`, `audio_neglect`,
`insufficient_visual_attention`, `visual_information_loss`,
`mislocalized_attention`, `late_suppression` (also offered to the M3 prompt)
route to the analyzer that tests them. The video list named the unregistered
`relative_attn` (silently dropped); it is now `relative_attention`, and a test
fails on any unregistered name in the routing tables. `attribution_patching`
follows `causal_trace` in the image / audio / video lists (the video list now
has both) and under `visual_information_loss` / `late_visual_integration`.

### Changed — `hf_local` provides `GRADIENTS`

`HFLocalModel.forward(spec=CaptureSpec(with_grad=True))` now keeps the autograd
graph (it was always `no_grad`, and `with_grad` was ignored), and `hf_local`
declares `Capability.GRADIENTS`, so `gradcam` / `generic_attention` are offered
for local models. The default forward is still `no_grad`. Gradient analyzers use
`torch.autograd.grad` on hooked activations and never write parameter `.grad`.

### Docs — analyzer zoo regenerated from the registries

`docs/analyzers.md` listed 29 of the 46 registered analyzers and 16 of the 57
model specs, and several listed rows had drifted from the code (`rollout` is
registered as `attention_rollout`; `linear_probe` is implemented, not a stub;
`mm_shap` and `relative_attention` cover more than images; two citations pointed
at the wrong paper). The page is now organised by `evalrx/analyzers/` subpackage
and by model group, and its tables are generated by `tools/gen_analyzer_docs.py`
(`--check` exits 1 when the page is stale;
`tests/test_analyzers/test_analyzer_docs.py` runs the same check).

## [0.1.2] — 2026-09-11

First release under the `evalrx` name (formerly published as `evalvitals`
0.1.0/0.1.1) — see "Changed — project renamed EvalVitals → EvalRX" below.
Versioning continues `evalvitals`'s sequence (0.1.0, 0.1.1) rather than
restarting, since `v0.1.0`/`v0.1.1` are already taken as git tags in this
same repository's history.

### Breaking — `RunLogger` (V1) removed; `RunLoggerV2` is the only run logger

`RunContext` no longer takes a `logger_version` argument — there is nothing
to select between. Removed outright: `evalrx/eval_agent/run_logger.py`
(the `RunLogger` class), its own test suite, and every "try V1, fall back to
V2" branch in the report/observability readers (`evalrx/reporting/dynamic.py`,
`html_report.py`, `case_study.py`, `server.py`, `evalrx/observability/tracer.py`,
`evalrx/analysis/dashboard.py`) and in
`examples/dataset_selection/llm_benchmark/run_pipeline.py`'s own confirm-only
reloader. A run written by V1 — `run_log.jsonl`, `manifest.json`,
`README.txt`, `figures/`/`prompts/`/`experiments/`/`tools/`/`workspace/`/
`fixes/` — is no longer readable by anything in this package; re-run it under
`RunLoggerV2` (`run.json` + `M1/log.json`..`M5/log.json`) if you need it in a
current report/dashboard. `log_schema.py`'s `build_schema`/`build_v2_schema`
are merged into one `build_schema()`; `RUN_LOG_SCHEMA_VERSION` bumped **5 → 6**
(the merged envelope now unconditionally requires `event_seq`/`stage`/
`span_id`) and moved from `run_logger.py` to `log_schema.py`. See
`evalrx/eval_agent/RUN_LOGGER_V2.md` for the full layout and migration
history. `examples/benchmark/tools/extract_figure_data.py` (a standalone
tool outside the `evalrx` package) got its own, independent V1→V2 conversion
in the same pass, including two real reads it was still doing from a
sibling-file convention V2 never produces (per-analyzer `.result.json`,
per-phase `_m2_stats_results.json`) — now reads `M1/log.json`'s inlined
per-analyzer results and `M2/log.json`'s inlined `stats_results` instead.
Also fixed along the way: `evalrx/reporting/case_study.py`'s M1 signal-curve
and multiplicity-survivor helpers were calling the V1-only artifact glob
directly instead of the already-V2-aware `_m2_sources()` helper, so they
silently returned nothing for any V2 run — every V2 run's M1 bar chart and
survivor list, not just old-archive-reading.

### Changed — project renamed EvalVitals → EvalRX

Breaking. The import/package name, console scripts, and every on-disk/data
identifier changed together:

- Package: `evalvitals` → `evalrx`; `import evalvitals` no longer works.
- Console scripts: `evalvitals`/`evalvitals-explore` → `evalrx`/`evalrx-explore`.
- Env vars: `EVALVITALS_*` → `EVALRX_*` (`EVALRX_HF_CACHE`,
  `EVALRX_LANGFUSE_MODE`, `EVALRX_DATASET_SELECTION_DIR`,
  `EVALRX_VALIDATE_LOG`, `EVALRX_GIT_COMMIT`, `EVALRX_REPORT__*`) — update
  `.env` files and shell profiles.
- State/cache dirs: `.evalvitals-cache/`, `.evalvitals/langfuse_outbox.sqlite3`,
  `.evalvitals-langfuse-outbox.sqlite3`, `evalvitals_chat_output/`,
  `evalvitals_web_runs/` → the `evalrx` equivalents. Existing run trees under
  the old names are invisible to the new code; move or symlink them if you
  need the old outputs read back.
- `run_log.jsonl`: the `evalvitals_version` field on every event is now
  `evalrx_version`, and `RUN_LOG_SCHEMA_VERSION` bumped **4 → 5** per the
  documented rule (a renamed field is a breaking schema change). The
  published schema's `$id` moved to
  `https://evalrx.dev/schemas/run_log.schema.json`. The schema stays
  permissive on unknown fields, so old logs still parse; a strict
  `evalrx_version`-keyed reader needs the version bump to tell old and new
  logs apart.
- Repo: `github.com/evalvitals/evalvitals` → `github.com/evalvitals/evalrx`
  (org unchanged); the PyPI package is republished as `evalrx` (the old
  `evalvitals` releases on PyPI are not renamed in place).

### Added — the case-study sheet in the served report

A run's evidence was spread across five stage views a reader had to assemble
themselves, which is the wrong shape for the question people actually arrive
with: what happened, start to finish. `evalrx/reporting/case_study.py`
compiles the run into one sheet — what the probes asked in plain language, the
funnel from measurements taken to signals forwarded to M2, the forest plot of
what survived multiplicity correction, the hypotheses, the held-out verdicts,
the L1–L4 repair ladder with every candidate the search tried, the accepted
repair as steps, and the paired before/after — and `CaseStudySheet` renders it
directly under the journey graphic, in the report a dropped `.zip` produces.

It reads the run's own artifacts and nothing else, and accepts either level of a
zipped run (the run directory or the `logs/` inside it, both of which people
zip). It is the reporting-side twin of
`examples/benchmark/tools/extract_figure_data.py`, deliberately sharing its
block and field names; `tests/test_analysis/test_case_study_sheet.py` runs both
over one synthetic run and holds their numbers to each other, because two
readers of the same artifacts drifting apart is how one run acquires two
plausible descriptions.

The caveats travel with the sheet rather than being left to the reader: a repair
accepted with no supported hypothesis, a fix that broke previously-correct
cases, a chart plotting one of several surviving signals, an illustrative case
drawn from the explore split. A run with no probe or stats artifacts yields no
sheet at all — the section is dropped rather than rendered as zeroes.

`REPORT_DATA_VERSION` 15 → 17 and the catalog `evalrx-report@1` → `@2`: a
cached report composed against the old catalog cannot name the new component,
and a cached payload from before the sheet has no probe phrases to render.

### Fixed — `extract_figure_data.py` re-anchors `trial_root` on the run root

The run log records the writer's absolute path — inside a container that is
`/app/work/outputs/<run>/logs/...`, which exists on no host — and relpath
against it emitted a `../../..` chain whose length depended on where the reader
sat. The accepted repair's `trial_root` is now the run-root-relative
`logs/fixes/<NN_name>` whenever that directory exists under the run being read,
with the old behaviour kept for paths that genuinely live elsewhere.

### Added — `examples/benchmark/tools/extract_figure_data.py`, run dir → case-study figure data

A benchmark run's numbers were previously readable only through the dashboard or
by hand-reading `logs/artifacts/`, which is the wrong shape for producing a paper
figure. The new tool takes a run root — the directory `_common/runner.py` writes,
holding `summary.json` and `logs/` — and emits the same numbers in three shapes:
a sectioned JSON document for reading, a flat JSONL stream for plotting code, and
a Markdown write-up of the figure with character-bar charts. Standard library
only; it imports nothing from `evalrx` and reads only run artifacts.

One record per figure block: the header strip, the M1 analyzer families and the
signal bar chart, the M2 correction families and per-test rows (explore and
held-out kept apart), the M3 hypotheses with the critic's objections, the M4
held-out verdicts, the M5 L1–L4 repair ladder, the accepted repair, the paired
held-out validation, and one illustrative case. Every record carries the artifact
path it was read from, so a number in a figure can be traced back.

M1 also ships as a reader sees it rather than as field names: `probe_questions`
lists what the probes actually asked in plain language (keyed by the per-case
field, because one analyzer often asks two questions and one question is often
answered by two analyzers), over a `measurement_inventory` that states why each
measurement was kept or dropped — it saw the answer key, it never varied, it
covered only part of the batch. The funnel's two ends are the numbers M1 and M2
must agree on: `n_measured` probes taken, `n_forwarded` entering the
multiplicity-correction family, which is also the BH denominator and the forest
plot's row count.

The drawing half ships as an Agent Skill, `tools/case-study-figure/`: point it at
a run root and it runs the extractor, then draws the SVG from the JSON —
`SKILL.md` for the workflow, `references/figure-spec.md` for the layout
coordinates, palette and per-card field mapping, plus a target-style PDF and two
finished SVGs drawn from the two runs in `samples/`. Install it with `cp -r` into
`~/.claude/skills/`, or hand it to a coding agent with `explore --skill <dir>`.
The skill makes `qa_flags` binding — an example case drawn from explore may not
be written up as "fixed", a repair accepted with no supported hypothesis must
carry the callout, a fix that broke cases must print the broken count next to the
gain.

Because a figure fails silently — a plausible wrong number gets printed, nothing
raises — each extraction also self-checks into `qa_flags`: two hypotheses sharing
one test and effect, a verdict whose observed sign contradicts its stated
direction, a repair accepted with no supported hypothesis, several surviving
signals where the chart shows one, a continuous signal that was quartile-binned,
an illustrative case drawn from explore, and a fix that broke previously-correct
cases.

`tests/test_examples/test_figure_data_extract.py` pins those numbers on a
synthetic run, including an AST check that the `summary.json` keys the tool reads
are still the ones `_common/runner.py` writes.

### Added — dashboard case-study view for paper-method bench runs (audio + image)

`evalrx dashboard` now recognises a third run shape: a paper-method bench
run under `examples/` (a report with `baseline` + `auto_fix`, e.g.
`examples/agent_loop/qwen2_audio_tcd_mmau/outputs/tcd_mmau.json`). Those
reports record per-case outcomes by id only — the question, options and media
file live in the benchmark manifest beside them — so a repaired case was
previously just a bare uuid with nothing to inspect. The new
`evalrx/analysis/case_studio.py` (Streamlit-free, like `workbench.py`)
joins the two, resolving the manifest from the report's `dataset.manifest`
pointer or, for older reports, by id-coverage across the conventional sibling
locations, and normalising MMAU's `instruction`/`choices`/`audio_path` and the
VLM slices' `question`/`options`/`image` into one case view.

The dashboard renders it as three tabs (Run Overview / Case Study / Repair
Methods). Case Study plays each case's stimulus — an `<audio>` element for
audio benchmarks, the image for visual ones — beside the question and its
options, so a human can answer the item themselves; blind mode (on by default)
hides the correct answer, the model's answer and the repair verdicts until an
answer is locked in, and disables the outcome filter while on so filtering
cannot leak the answer. Human answers are scored against the model on the same
cases, in-session only. Repair Methods describes what each candidate actually
changes (mechanism, prompt template, configuration), its paired McNemar /
e-value verdict, and a per-flipped-case button that jumps to that case.
`qwen2_audio_tcd_mmau/run.py` now writes the `dataset` pointer so its reports
are self-describing.

### Added — L4 fix tier: first executable shape (LoRA on the language model)

`FixAgent`'s L4 (parameter space) tier previously only recorded a
`FinetuneSpec` recipe for a human decision. `run_lora_repair`
(`fix_internals.py`) now executes the one recipe shape this v1 supports —
`method="lora"` on `target="llm"` — end to end: LoRA is spliced into the
model's underlying HF module via `peft`, trained on a caller-supplied
diagnosis-only pool (`FixAgent(finetune_pool=...)`, never the batch being
validated), generated against the validation batch, and unloaded again —
validated through the exact same paired McNemar + e-value machinery as
every other tier, so L4 is no longer a special case in the outcome. Every
other recipe shape (`method="sft"`/`"full"`, `target="vision_encoder"`/
`"projector"`) is still recorded, not executed, with a reason naming what's
missing. `dataset_recipe` (free judge-written text) is deliberately never
interpreted — training data is a fixed default (failing cases as SFT
targets, passing cases as anti-forgetting ballast) rather than another
judge call producing executable code. New optional dependency group
`evalrx[finetune]` (`peft`). See `fix_internals.py`'s module docstring
and `FixAgent.__init__`'s `finetune_pool` parameter.

### Added — S-tier paper-method full-arc experiment on V*Bench and HR-Bench 4K

`examples/vlm_paper_benchmark` gained an HR-Bench 4K data surface (base64
image fallback and lettered-option support in the downloader), endpoint
overrides for `run_autofix.py` (`AUTOFIX_MODEL_ID` / `AUTOFIX_BASE_URL`), and
a recorded five-batch experiment (`experiments_s_tier_2026-08.md`): diagnosis
matched the DyFo/DC² failure mechanisms in every batch and
`detector_visual_search_consensus` led all five disjoint batches
(+40/−12 pooled), but combined anytime-valid evidence stopped at e = 13.85 < 20
— the gate declined to certify, which is the designed honest outcome. The runs
also surfaced that parseable judge proposals displace the paper-inspired
default candidates (workaround: `--paper-methods-only`), filed as an upstream
improvement candidate.

### Added — L2 loop policy VALIDATED by cross-task replication (the loop's first shipped fix)

The pre-registered `L2_loop_policy` arm (block identical repeats + force a
final answer) ran on five further VTC-Bench tasks at 2B — independent batches,
one arm, no peeking. It replicated in every one:

| task | n | baseline→L2 pass | effect | e |
|---|---|---|---|---|
| counting | 85 | 16→20 | +0.047 | 0.48 |
| chart | 100 | 1→23 | +0.220 | 27962 |
| color | 90 | 8→15 | +0.078 | 0.97 |
| math (MC subset) | 66 | 3→14 | +0.167 | 19.5 |
| measure | 105 | 7→26 | +0.181 | 1381 |
| spatial | 44 | 6→17 | +0.250 | 45.0 |

E-values multiply across independent batches: combined e ≈ 1.6×10¹⁰ ≫ 20 —
the anytime-valid bar is cleared and the fix is validated. Two lessons the
process itself taught: the diagnosis task (counting) was the fix's WEAKEST
batch — a single-task read would have under-sold a real repair — and the 2B
failure structure found on counting (loop until the budget dies, answer
nothing) is family-wide: fail rates 0.81–0.99, empty-answer shares up to 80%,
judge modes led by FM-LOOP almost everywhere.

### Added — Escalation results: 2B/4B/8B on vtcbench counting

Rerunning the full M1→M5 arc at 4B and 8B (`run_m1.py --model ... --out
outputs_<tag>`, parametrized `run_explore.sh`, `run_m5.py`) turned the single
diagnosis into a scaling study:

- **The capability wall is flat** — pass 16/16/18 of 85; mean k-rerun success
  rate 0.26/0.25/0.22. Dense counting does not yield to 2B→8B scaling.
- **The failure phenotype migrates**: identical-repeat loops at 2B (has_loop
  54/85, 93 policy-blocked repeats) → varied tool churn that never concludes
  at 4B (has_loop 8/85, zero repeats to block, 30 empty answers) →
  perception/reasoning-limited at 8B. The held-out-confirmed invariant at
  every scale is the budget-exhaustion family.
- **Fix efficacy tracks the phenotype**: the L1 description warning only
  helps where identical repeats exist (+0.024 at 2B, ≤0 after); the L2
  forced-answer policy GROWS with capability — +0.047 → +0.094 → **+0.141 at
  8B (30/85 vs 18, 17 fixed / 5 broken, e = 6.92)** — rescued turns convert
  to correct answers only when the model has actually seen enough.
- **Nothing ships**: e-BH rejects none at any scale (the anytime-valid bar is
  e ≥ 20; the 8B L2 arm would clear a classical McNemar at p ≈ 0.008). The
  recorded recommendation is independent replication — e-values multiply
  across batches.

Operational note: an 8B tool-shap conversation exceeded a 32k serve window;
8B runs use `--max-model-len 49152` and the precompute now stubs failed runs.

### Added — Loop-policy options + the M5 paired fix experiment (inconclusive, correctly)

The two held-out-confirmed causes became deployable configuration:
`Agent(block_repeat_calls=True)` refuses an identical consecutive tool call
(nudge observation, `span["repeat_blocked"]`), and
`Agent(force_final_answer=True)` spends one toolless turn to force an answer
when the budget runs out (`terminated="forced_final"`);
`run_batch(agent_kwargs=...)` passes them through. `run_m5.py` pairs three
fix arms against the recorded baseline with anytime-valid e-values and e-BH
across the family, plus no-free-lunch accounting.

Recorded verdict on Qwen3-VL-2B counting: every arm moves the right way
(16→18/20/21 of 85, monotone dose-response, mechanisms demonstrably engaged
— 37 forced finals, 93+ blocked repeats, 7/22 empty-answer cases recovered)
and **e-BH rejects none of it**. The loop was the symptom; the capability is
the cause. The run ends inconclusive and recommends escalation (bigger
checkpoint, or a scaffold that counts detector boxes itself) instead of
shipping a prompt tweak as a win.

### Added — vtcbench_diagnosis example: the first end-to-end agent diagnosis

`examples/agent_demos/vtcbench_diagnosis/` runs one VTC-Bench task (default:
counting, 85 four-way MC cases) through the whole agent arc: vLLM-served
Qwen3-VL with zoom+detect under a ~1MP per-view budget → MC grading (a run
that never answers IS a failure) → the full M1 probe set → `records.json` →
`evalrx explore` with a 0.6/0.4 held-out confirm.

First recorded run (Qwen3-VL-2B): 81% fail. In-sample, loop-share signals
looked strong (AUC ≈ 0.75–0.80) — held-out kept only 3 of 7 frozen recipes:
*budget_exhausted*/*empty_answer* (every run that used all turns without
answering failed; held-out fail 1.00 vs 0.76) and *single_tool_only* (sign
FLIPPED on held-out — more tool use predicts failure, consistent with the
negative tool-Shapley mass). The tool-description-gap hypothesis came back
`not_testable` with the judge explicitly demanding the intervention test —
the M5 handoff the agent-aware M3 hint exists to produce. Practical notes
captured in the scripts: counting originals exceed a 16k context in vision
tokens (serve with `--mm-processor-kwargs '{"max_pixels": ...}'`), and the
explore CLI's default `--timeout-sec 120` truncates real analyses.

### Added — Agent-aware M2/M3: hypotheses that point at fixable causes

The statistical machinery needed no structural change for agent trajectories
(leak isolation, categorical recipes and the held-out flow all apply as-is —
`failure_mode == "FM-LOOP"` compiles to a testable 0/1 recipe today). What
changed is the guidance layer:

- M3 is now agent-aware: when the exploratory report references
  trajectory-column families, `HypothesisAgent` appends a hint steering
  hypotheses toward INTERVENABLE causes — prompt wording, tool descriptions,
  tool subsets, loop policy (the black-box fix surface) — and spelling out
  the column-family semantics (`shap_outcome_*` = causal attribution,
  `success_rate` = stability not capability, `failure_mode` = judge label to
  verify, `total_*` = cost). TEST lines may propose interventions, not just
  observational splits.
- `trajectory_records.AGENT_QUESTION_TEMPLATE` — the standard M2 question
  for agent records, pinned by test to the flattener's actual columns.
- The interventional probes' caveats now travel with their findings:
  held-out verification must RE-RUN `reliability_probe`/`tool_shap` on the
  held-out cases (never reuse exploration-set values), and
  `tool_shap.baseline_pass` is sanity, not signal.

### Added — Agent scale path, perception tools, and four new M1 information sources

Second wave of agent-under-test diagnosis: run agents at batch scale on any
backend, and make M1 emit *interventional* evidence (cost, reliability, tool
attribution, failure taxonomy) — not just single-run observations.

- Built-in OpenAI-compatible client (`evalrx.models.backends.openai_compat`):
  `openai_runtime(base_url=...)` wires `compose(key, "api")` to any
  OpenAI-compatible endpoint — a local `vllm serve` (verified end-to-end with
  Qwen3-VL + the hermes tool parser), OpenAI, or a gateway. Content-block
  images become data URLs; sampling defaults to `temperature=0`.
- `run_batch(handle, cases, tools_factory=..., concurrency=N)` — the M1-scale
  batch driver: per-case tool binding, threaded for API handles (local
  backends forced sequential), one failed case yields an error-stub
  trajectory instead of killing the batch.
- `GeminiModel.chat()` — native Gemini function calling (deliberately not the
  OpenAI-compat bridge), inline-PNG images, `tool_call_style="native"` routes
  it to the OpenAI codec. `generate()` now actually sends the image.
- New perception tools (`evalrx.models.tools`): `image_ocr` (easyocr
  default engine, region support) and `image_detect` (open-vocabulary
  Grounding DINO; detections come back as fractional boxes PLUS an annotated
  image the model can look at). Engines are injectable and lazily built.
- Cost accounting end-to-end: every agent turn records `latency_ms` /
  `prompt_tokens` / `completion_tokens` on the step span (all three chat
  backends fill usage), totals land in trajectory metrics and as
  `total_*`/`mean_turn_latency_ms` record columns.
- Trajectory→records bridge (`evalrx.analysis.trajectory_records`):
  flattens trajectories into `records.json` rows (loop volume, per-tool call
  counts, error rates, repeated-call structure, images returned, termination,
  cost) that `evalrx explore` and `build_stats_input_from_records`
  consume unchanged; `Step.from_dict` / `Trajectory.from_dict` reload
  persisted runs.
- Three new M1 analyzers (AGENT priority list is now seven deep):
  - `reliability_probe` — re-runs each case k times (injected runner) and
    reports pass@k vs pass^k, flakiness, answer agreement, and trajectory
    variance: capability failures and stability failures are different
    diagnoses.
  - `tool_shap` — AgentSHAP-style Shapley attribution over TOOL SUBSETS, with
    the value function changed for diagnosis: primary = outcome flip under an
    injected grader, secondary = answer similarity to the all-tools baseline.
    Exact for kits of ≤4 tools (all 2^N subsets), Monte-Carlo beyond. Also
    reports `no_tools_pass`/`tools_needed` — whether tools matter at all.
  - `trajectory_rubric` — LLM-judged failure-mode code (compact MAST-inspired
    taxonomy for single-agent tool loops) plus five 0-2 rubric dimensions;
    stamps `Step.failure_mode` at the judged first-error step.
- Analyzer selection is now data-aware: trajectory-carrying cases flip
  `StrategyProbe.detect_kind` to AGENT even for VLM handles (fixes the
  image-wins rule hiding agent analyzers), threaded through ProbeAgent; the
  four existing agent analyzers now declare text+image modalities.

### Added — Multimodal agent tool loop: image cases, image-returning tools, serialized trajectories

First step of agent-under-test diagnosis (a VLM that calls visual tools to
solve a task, with the run captured for trajectory analysis). The existing
backend-agnostic `Agent` loop + `Trajectory` schema stay the skeleton — no
external agent framework is introduced; frameworks remain potential *subjects*
adapted in via `Trajectory.from_records`.

- `Agent.run` is now multimodal end-to-end: `case.inputs.image` enters the
  first user message as a transformers-style content block, and a tool result
  carrying images gets them re-injected as a follow-up user message — the
  model *sees* what its tool produced (the o3 / Qwen3-VL-demo zoom mechanism).
- New `ToolResult(text, images, meta)` (`evalrx.core.tool`): model-visible
  text, re-injectable images, host-only meta recorded on the trajectory step.
  Plain return values keep working; errors keep the standard
  `"[tool error in ...]"` envelope (what `ignored_obs` matches).
- `HFLocalModel.chat()` gains a VLM path: content-block images are collected
  across the whole conversation and routed through the processor, so
  placeholder tokens line up with pixels; tool schemas still render via the
  chat template (Hermes text parsing, no server needed).
- Trajectories serialize: `Step.to_dict()` / `Trajectory.to_dict()`, and
  `FailureCase.to_dict()` now includes the trajectory. Images degrade to
  `"<image WxH>"` descriptors — trajectories reference media, never embed it.
- New `evalrx.models.tools` package (subject-side tools; deterministic,
  model-agnostic schemas): `zoom_in_tool` crops a bbox, upscales it (LANCZOS,
  short side → 672, ≤4x) and returns it as a new image. Accepts fractional
  coordinates but auto-detects pixel and Qwen-style 0-1000-grid boxes,
  recording `coord_mode` on the step — the convention the model actually used
  is evidence, not noise.
- New example `examples/agent_demos/visual_zoom_agent/`: the minimal
  trajectory on a real checkpoint (Qwen3-VL-2B, one COCO image). The first
  recorded run already exhibits a diagnosable failure — three consecutive
  identical zoom calls, flagged by the existing `LoopDetector` when fed the
  reloaded trajectory.

---

Everything below this line was published to PyPI as **`evalvitals`**, before
the rename — see [0.1.0]'s "Changed" entry above. Version numbers restart at
0.1.0 for `evalrx`, so `[0.1.0] — 2026-07-10` below is the *original*
`evalvitals` 0.1.0, not this package's.

## [0.1.1] — 2026-07-26 (evalvitals)

### Added — Plain-language headlines for M2 takeaways and M3 hypotheses

Reader feedback: `exploratory_report.json`'s takeaway/hypothesis headlines
were often unreadable to a non-technical reader (e.g. `"focus_share
separates FAIL from PASS at AUC 0.82 (CI 0.77-0.87)"`). Asking the prompt for
"plain language" alone didn't hold — the model kept reusing the jargon-heavy
technical line, so this adds a host-side check, not just a prompt tweak.

- Each M2 takeaway now carries a required `plain_title` (jargon-free,
  one-sentence headline) alongside the existing `title` (precise technical
  line with the numbers). Each M3 hypothesis carries `plain_statement`
  alongside `statement`.
- New `evalrx.analysis.plain_language.jargon_violation()` — flags a
  missing headline, a verbatim copy of the technical line, banned stats
  jargon/acronyms (AUC, collinear, logistic, p-value, quantile, ...), or
  stray symbols (→, ρ, σ). Shared by both M2 and M3.
- M2: a jargon violation reuses the existing repair-attempt budget
  (`_run_explore_loop`) to ask for a rewrite; if attempts run out the report
  still returns `ok=True` with the violation logged to `critique` rather than
  failing the whole analysis.
- M3 (`HypothesisAgent`): one bounded extra generation call rewrites only the
  flagged `PLAIN:` lines; falls back to the original hypotheses if the
  repair itself doesn't fix it.
- Dashboard (`dashboard_app.py`): takeaway and hypothesis cards render the
  plain headline first, with the technical line demoted to a small secondary
  "Technical detail" line. Falls back to `title`/`statement` for older
  reports that predate this field, so nothing existing breaks.

### Changed — one chart authority across the bundled skills; nature-figure palette synced

Deduplicates the overlapping style/chart rules the skill audit surfaced:

- **eval-chart-style (v0.4.0) is now the single chart authority.** Its policy
  table absorbed the figure kinds outcome-driver-analysis used to prescribe —
  one-variable EDA distributions (histogram / count bars), regression
  odds-ratio forests, predicted-probability curves with CI bands, and ROC +
  calibration plots — and gained an explicit arbitration clause: when another
  installed skill calls for a specific chart, keep its statistical intent but
  render it under this table's chart types and §1's palette. The staged
  `skills_hint` carries the same precedence sentence.
- **outcome-driver-analysis (v0.2.0) keeps the WHAT, defers the HOW**: a new
  "chart types and palettes" clause makes its step-2/3/7 figure prescriptions
  the standalone fallback (used only when no chart-style skill is installed);
  step 3's boxplot wording now names the deference explicitly. Also removes
  the dangling reference to a never-bundled `clear-technical-writing` skill.
- **nature-figure's canonical palette constants synced** (Apache-2.0
  modification, notice added to its README): `PALETTE`/`DEFAULT_COLORS` in
  `references/api.md` + `references/design-theory.md` re-valued to the
  dataviz-validated palette — key names and family semantics unchanged, ramps
  (`#7ec07e→#4ca74b→#008300`, `#ee9999→#e97675→#e34948`) and the 5 chromatic
  series slots re-validated with the dataviz checker; the 6th series slot is
  now muted ink `#898781`, documented as reference/background only. Because
  the host spec renderer (`viz/style.py::load_nature_style`) parses those
  constants at runtime, host-rendered spec PNGs now share the same palette as
  agent figures and host plotly charts — closing the last palette divergence
  (`NATURE_COLORS_FALLBACK` mirrored). Tutorial/example hexes elsewhere in
  the vendored skill are illustrative and were deliberately not rewritten.

### Added — `run_codebase`: run a user's codebase, then explore the results

New standalone entry point bridging the run infrastructure
(`evalrx.agent_runtime`) and the analysis entry (`evalrx.explore`):
given a path to an existing evaluation/inference codebase, a CLI coding agent
runs it inside an isolated copy (the original is never modified), harvests
the per-case results it writes (`records.json`, one row per case with a
`label` plus input/prediction/target fields — one repair turn if nothing
usable was produced), and hands them straight to `explore()` (M2 + M3).

- `evalrx.run_codebase(path, ...)` / `evalrx.analysis.run_codebase`
  (library) — returns a `CodebaseRunResult` (`records`, `ran_ok`, `explore`,
  `error`, ...).
- `evalrx run-codebase ./my_repo [--backend ...] [--out ...] [--dashboard]`
  (CLI) — persists the workspace, harvested records, and explore artifacts
  under `--out`; `--no-explore` skips the M2/M3 step.
- See [quickstart.md#run-a-codebase-then-explore](docs/quickstart.md).

### Added — ProbeLLM-style failure-mode synthesis: failure-aware clustering + hierarchical MCTS probe search (VLM)

Deeper integration of arXiv 2602.12966 ("ProbeLLM"), which already inspired
`eval_agent`'s failure-mode-clustering design (see the 2026-07-10/11 refactor
entry below) — two further pieces from that paper, both additive:

- **`evalrx.analysis.cluster_failures`**: two new opt-in, off-by-default
  parameters. `expected_col`/`error_fn` fold a failure-*mechanism* signal into
  each FAIL case's vectorized text (LLM-described when `judge` is given,
  deterministic `"expected=... got=..."` fallback otherwise), so grouping
  reflects *how* the model failed, not just what the prompt was about.
  `boundary_aware=True` keeps non-FAIL rows as a contrast pool and pairs each
  cluster's peripheral cases with their nearest verified non-failure
  (`FailureMode.boundary_pairs`), surfaced to the LLM namer to describe
  *where* the failure boundary sits. Existing callers see byte-identical
  output — neither parameter is used unless explicitly passed.
- **`evalrx.analysis.probe_search`** (new, standalone): `ProbeSearch`, a
  hierarchical two-level MCTS (Macro = broad topical coverage, Micro = local
  refinement around recurring failures) that adaptively synthesizes and
  evaluates *new* test cases rather than analyzing an already-collected
  dataset, via three injected callables (`generate_macro`/`generate_micro`/
  `verify`) — no model/judge/eval_agent dependency in this module.
- **`evalrx.eval_agent.ProbeSearchAgent`** + **`VLMProbeCandidateGenerator`**
  (new): wire `ProbeSearch` to a real target model and judge for VLM QA —
  `CaseDiscoveryAgent` as the verifier, paraphrase-based Macro/Micro question
  generation over a fixed (image, expected) seed pool as the generators (v1
  scope: paraphrase only, never new imagery or an unverified new gold
  answer). Also exposed as `AgenticDiagnoseLoop`'s new `search_probes` tool
  (host-capped via `max_calls`), reusing the loop's own decision judge/model.
  `result.failure_cases` is a plain `CaseBatch` that feeds directly into
  `cluster_failures` above.
- See [m2_analysis.md#probe-search--hierarchical-mcts-failure-discovery-vlm](docs/m2_analysis.md)
  and `docs/architecture.md`'s package-layout/stage-contracts sections.

### Added — held-out verification for ANY explore run (`analysis.holdout`, workbench modes)

- **`evalrx.analysis.holdout`** (new): the deco_hallu pipeline's phase 2,
  generalized to any dataset the explorer can load. `split_records` carves a
  deterministic, outcome-stratified explore/holdout partition BEFORE
  exploration (wraps the fused pipeline's split); `holdout_confirm`
  re-evaluates the explorer's frozen recipes verbatim on the held-out rows
  (`compile_recipe`, no re-fitting), rebuilds two-group sufficient stats,
  adjudicates with `adjudicate_signals(split_label="held_out")`, and has an
  optional duck-typed LLM judge grade each M3 hypothesis
  (supported/partial/refuted/not_testable + surgery routing; `judge=None` →
  `not_judged`). A generic `failure_indicator` maps arbitrary binary outcome
  columns (fail-like value → boolean/0-1 → minority class, with the rule
  recorded in the report); non-binary outcomes degrade honestly to skipped
  verdicts instead of inventing one.
- **`evalrx explore --holdout-frac F [--holdout-confirm] [--holdout-seed N]
  [--judge-model M]`**: with a fraction the explorer only ever sees the
  explore share (the held-out rows are persisted to `holdout_records.json`);
  with `--holdout-confirm` the question additionally demands FROZEN,
  threshold-explicit recipes and `confirm_report.json` lands next to the
  exploratory report — the dashboard's Held-out Verdicts tab fills in.
- **Workbench "New analysis" modes**: a mode selector — *Explore only
  (M2 + M3)* vs *Explore + held-out verification* — with an adjustable
  explore : verdict split (defaults 1 : 0 and 0.6 : 0.4). In explore-only
  mode a sub-1.0 share reserves the remainder untouched; in verification
  mode it becomes the verdict half. The job record carries
  mode/explore_share/holdout_frac.

### Changed — one fixed five-tab layout for every explore result; the web workbench as the unified surface

- **Fixed tab set** (`dashboard_app.render_explore_report`): every
  explore-shaped result — plain `evalrx explore` run, held-out pipeline
  run, uploaded-zip run — now shows the same five tabs (Problem Setting /
  Exploratory Analysis / Hypotheses / Held-out Verdicts / Fix). Stages a run
  never reached render as greyed **"not available"** placeholders saying what
  the panel would show and which phase produces it (`confirm_report.json` /
  `fix_report.json`), instead of the tabs appearing and disappearing between
  runs. `SKIP_FIX=1` pipeline runs get real verdicts in tab 4 and a greyed
  tab 5. Applies to `evalrx dashboard` and the workbench alike (shared
  renderer).
- **`evalrx web --attach DIR`** (repeatable): existing result directories
  (explore outputs or loop runs) are listed read-only (📁) in the workbench
  sidebar next to uploads, rendered with the same views `evalrx dashboard`
  would use — one page holds "upload a .zip to start a new analysis" AND the
  results other scripts already produced. `run_web.sh` auto-attaches the
  example's `outputs_attn_full` / `outputs_pipeline/1_explore` / `outputs`
  when present (`ATTACH_DIRS` env override).

### Changed — eval-chart-style skill synced to the redesigned theme palette

The dashboard redesign swapped `eval_viz_theme`'s palette for the
dataviz-validated light/dark palette, which left the bundled eval-chart-style
skill teaching the retired colors — agent-drawn PNGs and host-rendered charts
would have disagreed (most visibly PASS: neutral slate vs status green). The
skill's §1 now carries the light-mode values of the same palette: FAIL
`#d03b3b` / PASS `#0ca30c` (reserved status colors), inconclusive `#fab219`
(amber, with the label-not-color-alone rule), leaky `#898781`; the 8-slot
fixed categorical order (`#2a78d6` …) with green/red slots skipped next to
outcome hues; ordinal blue ramp `#86b6ef → #2a78d6 → #104281` (validated);
diverging `#2a78d6 ↔ #f0efec ↔ #e34948` — the categorical red, deliberately
not the FAIL red, so signed heatmaps can't impersonate the outcome.

### Added — `evalrx web`: upload-a-.zip explore workbench

- **`evalrx web [WORKSPACE]`** (new CLI subcommand) serves a Streamlit page
  (`analysis/upload_app.py`) where users upload a **.zip** of results
  (JSON/JSONL/CSV; zipped folders are unwrapped, `__MACOSX`/`.DS_Store` junk
  skipped, zip-slip rejected). Each upload becomes one run directory under the
  workspace and is analysed by the ordinary `evalrx explore` CLI (M2
  exploratory analysis + M3 hypothesis proposal) as a **detached subprocess**
  — closing the browser never kills an analysis; `job.sh`/`job.json`/
  `exit_code` make every run observable and re-runnable by hand. Finished runs
  render in place via the shared `dashboard_app.render_explore_report(...)`
  (extracted from the dashboard's explore view — same tabs, including the
  held-out verdict/fix tabs if pipeline artifacts appear later), and past runs
  stay selectable in the sidebar with live status (🟡 running / 🟢 done /
  🔴 failed / ⚪ stale).
- `examples/m2_statistics/deco_hallu_explore/run_web.sh`: turnkey launcher
  (`PORT`/`WORKSPACE`/`CODER_PROVIDER`/`CODER_MODEL`/`TIMEOUT_SEC` env
  overrides; these only pre-fill the form — each upload can override in the UI).
- Tests: `tests/test_analysis/test_upload_app.py` — zip staging (single-root
  unwrap, junk skip, zip-slip/empty rejection), job argv/record/wrapper, status
  transitions (running/done/failed/stale), and AppTest passes over the upload
  form, a finished run (explore tabs render), and a failed run (log + hint).

### Added — agentic orchestrator, standalone data-analysis package, failure-mode clustering

Four related changes make `eval_agent` more flexible/agentic and make
`evalrx.analysis` genuinely usable without the diagnosis loop:

- **`evalrx.agent_runtime`** (new): the CLI-agent runtime (sandboxing, code
  generation, providers, judge models, skills) shared by `evalrx.analysis`
  and `evalrx.eval_agent` — imports neither, so either can be used standalone.
- **`evalrx.analysis` is now dependency-free of `eval_agent`** — a new AST-based
  guard test locks this in permanently. The M2 stats stack (`StatsAnalysisAgent`,
  `stats_tools`, `stats_tool_agent`, `stats_tool_generator`, `AnalysisModule`) and
  the explorer's prompt templates moved here from `eval_agent`.
- **`evalrx.explore(...)`** (new): a one-call library entry point — path or
  in-memory records in, `ExploreRunResult` out; `out=None` keeps everything in
  memory. `evalrx-explore` CLI behavior is unchanged (thin wrapper over the
  same function).
- **`AgenticDiagnoseLoop`** (new, `evalrx.eval_agent.agentic`): a judge-decided
  alternative to `VLDiagnoseLoop`'s fixed M1→M2→M3→M4 cycle — a CLI judge picks the
  next tool each turn (`run_probe` / `run_stats` / `explore_data` /
  `cluster_failures` / `propose_hypotheses` / `test_hypothesis` / `run_surgery` /
  `run_fix` / `stop`) instead of a hardcoded sequence. The host enforces tool call
  caps, preconditions, and the stop-gate (declaring success requires an
  actually-tested, supported, protocol-consistent hypothesis — a premature
  `stop(resolved=true)` is rejected and fed back to the judge). `VLDiagnoseLoop`
  itself is unchanged. `run_log.jsonl` gains two event types, `agent_decision` and
  `agent_tool` (schema version 2 → 3).
- **`evalrx.analysis.cluster_failures(...)`** (new): groups FAIL cases into
  interpretable failure-mode clusters — pattern discovery over the raw failing
  cases, complementing M2's per-signal EDA. No required dependency (a pure-numpy
  fallback always works); install the new `[cluster]` extra
  (`scikit-learn`, `hdbscan`) for TF-IDF + density-based clustering. Wired into
  `DiagnosisAgent(failure_modes=...)` and as the agentic loop's `cluster_failures`
  tool.

### Breaking — module reorganization (no compatibility shims)

Several modules moved as part of the above. Two facades are kept
(`evalrx.eval_agent.cli_agent` and `.cli_skills`) — everything else below
requires updating the import path:

| Old path | New path |
|---|---|
| `evalrx.eval_agent.cli_types` | `evalrx.agent_runtime.cli_types` |
| `evalrx.eval_agent.cli_runtime` | `evalrx.agent_runtime.cli_runtime` |
| `evalrx.eval_agent.cli_transcript` | `evalrx.agent_runtime.cli_transcript` |
| `evalrx.eval_agent.sandbox` | `evalrx.agent_runtime.sandbox` |
| `evalrx.eval_agent.factory` | `evalrx.agent_runtime.factory` |
| `evalrx.eval_agent.experiment_harness` | `evalrx.agent_runtime.experiment_harness` |
| `evalrx.eval_agent.codegen` | `evalrx.agent_runtime.codegen` |
| `evalrx.eval_agent.providers.*` | `evalrx.agent_runtime.providers.*` |
| `evalrx.eval_agent.models.*` (`AgyModel`, `ClaudeModel`) | `evalrx.agent_runtime.judges.*` |
| `evalrx.eval_agent.skills.*` | `evalrx.agent_runtime.skills.*` |
| `evalrx.eval_agent.stages.stats_tools` | `evalrx.analysis.stats_tools` |
| `evalrx.eval_agent.stages.stats_agent` | `evalrx.analysis.stats_agent` |
| `evalrx.eval_agent.stages.stats_tool_agent` | `evalrx.analysis.stats_tool_agent` |
| `evalrx.eval_agent.stages.stats_tool_generator` | `evalrx.analysis.stats_tool_generator` |
| `evalrx.eval_agent.stages.analysis` (`AnalysisModule`) | `evalrx.analysis.analysis_module` |
| `evalrx.eval_agent.prompts.explorer` | `evalrx.analysis.prompts.explorer` |
| `evalrx.eval_agent.prompts.{stats_agent,stats_tool_generator}` | `evalrx.analysis.prompts.*` |
| `evalrx.eval_agent.loop.AutoDiagnoseLoop` | `evalrx.eval_agent.legacy.AutoDiagnoseLoop` |
| `evalrx.eval_agent.loop.SelfEvolveLoop` | `evalrx.eval_agent.legacy.SelfEvolveLoop` |
| `evalrx.eval_agent.loop.AutoDiagnoseReport` | `evalrx.eval_agent.loop_reports.AutoDiagnoseReport` |
| `evalrx.eval_agent.loop.VLDiagnoseReport` | `evalrx.eval_agent.loop_reports.VLDiagnoseReport` |

`from evalrx.eval_agent import X` (the top-level package) is **unaffected**
for every name above except the ones that moved to `legacy`/`loop_reports` —
those still import the same way from `evalrx.eval_agent`, just backed by a
different implementation module. `evalrx.eval_agent.loop` now contains only
`VLDiagnoseLoop`. `pip install evalrx[cluster]` (or `[all]`) adds
`cluster_failures`'s optional sklearn/hdbscan backends.

### Added — held-out hypothesis pipeline for the explore path (deco_hallu_explore)

- **Four-phase pipeline** (`run_attn_pipeline.sh`): the standalone explore
  path gains the loop's propose→confirm→fix arc with a REAL held-out design.
  Phase 0 `prepare_splits.py` carves the enriched data by its `split` column
  (explore=365 / validate=241). Phase 1 runs `evalrx explore` on the
  explore half only (the prompt tells the agent a validate half exists and
  demands frozen, threshold-explicit recipes). Phase 2 `test_hypotheses.py`
  re-evaluates each candidate recipe VERBATIM on the validate half
  (`operationalize.compile_recipe`, thresholds frozen — no re-fitting),
  rebuilds two-group sufficient statistics, adjudicates with
  `adjudicate_signals(split_label="held_out")` (a REJECT here is a real
  held-out verdict, unlike phase 1's in-sample screen), then an LLM judge
  grades each M3 hypothesis against the held-out table
  (supported/partial/refuted/not_testable + needs_surgery routing). Phase 3
  `run_surgery.py` hands the surviving hypotheses to the diagnosis loop's
  repair machinery — M4 confirm → M5 surgery → tiered fix (L1→L3b) on the
  loop example's frozen M1 batch (GPU) — and distills `fix_report.json`.
  Artifacts (`confirm_report.json`, `fix_report.json`) land next to the
  exploratory report for the dashboard to render.

### Changed — pipeline report: separate tabs + reader-facing repair digest

- **Tab layout** (`analysis/dashboard_app.py`): tab 3 is back to the PURE
  proposal view (identical to a plain explore run — verdict badges no longer
  bleed into it); held-out verdicts get their own tab 4 and the fix its own
  tab 5 (numbering adapts when only one artifact exists).
- **Fix tab digest**: `run_surgery.py` now distills the run logger's fix event
  (the single source of truth) into structured `fix_report.json` fields —
  per-candidate tier/name/repaired/broke/coverage/e-value/verdict, `best`,
  `ebh_survivors`, `refine_signal` — plus a `--distill-only` mode to rebuild
  the report from existing logs without a GPU rerun. The dashboard renders a
  deterministic narrative ("What was repaired, and how well": 🏆 winner with
  paired-flip counts and e-value, family-corrected survivors, a prompt-level
  vs internals-write contrast when the data shows one, and the refine signal)
  above the full candidates table.

### Added — dashboard renders the held-out pipeline (verdicts + fix)

- **Explore dashboard, tab 4** (`analysis/dashboard_app.py`): when
  `confirm_report.json` / `fix_report.json` sit next to the exploratory
  report, the view grows a "Held-out Verdicts & Fix" tab — validate-split
  metrics, the frozen-recipe re-adjudication table (REJECT here is a real
  held-out verdict, distinguished from tab 2's in-sample screen), per-
  hypothesis judge verdict cards, the M4/M5 confirmation table, and the fix
  recommendation. Tab 3's hypothesis cards gain held-out verdict badges
  (supported/partial/refuted/not_testable + surgery routing); without the
  artifacts the view is unchanged (three tabs, proposal-only wording).

### Changed — eval-chart-style: color range for non-outcome dimensions

- The semantic FAIL/PASS lockdown made every figure red/slate/grey, even panels
  sliced by something other than the outcome. §1 now adds: a 6-color
  categorical series order (from nature-figure's palette; the red slot is
  skipped whenever FAIL-red shares the panel) for checkpoint/object/multi-signal
  series, a single-hue luminance ramp rule for ORDERED dimensions (model size
  2B→4B→8B, ordered bins), and heatmap guidance (diverging Red-Blue around 0
  vs single-hue sequential). Semantic role colors still win wherever the
  outcome appears. `_skills_hint` describes the extended palette accordingly.

### Added — outcome-driver-analysis: statistical-method skill for the analysis stage

- **`outcome-driver-analysis` bundled skill** (`agent_assets/skills/…`, MIT,
  vendored from the user's project skill): a disciplined 8-step protocol for
  explaining a binary outcome — explanatory-variable EDA, per-variable tests
  WITH effect sizes, conditioning/Simpson's checks, marginal screening, a
  *justified* regression model (GLM vs mixed-effects reasoned from the actual
  clustering), fit diagnostics (VIF, ROC/AUC, calibration), and result
  visualization. Fills the standalone explore pipeline's biggest gap: marginal
  descriptive contrasts were never adjusted for confounders or the
  checkpoint-clustering structure.
- **Staged skill hint** (`explorer._skills_hint`): the prompt now stages skills
  by function — ANALYSIS METHOD (invoke outcome-driver-analysis BEFORE writing
  any analysis code) then FIGURE STYLING (eval-chart-style/nature-figure BEFORE
  plotting). Guards keep the sandbox contract intact: adopt the methodology,
  not the skill's file layout; infer intake from the data profile (never ask);
  takeaways stay DESCRIPTIVE (effect sizes + CIs; test statistics live in
  tables/artifacts, never phrased as significance verdicts — validity remains
  the confirm phase's job); with very few clusters prefer a fixed effect.
- Env: `statsmodels` + `scikit-learn` added to the venv (the protocol's Python
  path needs real inference; the repo previously had numpy-only stats).

### Added — figure skills on by default across claude/agy/codex

- **`eval-chart-style` bundled skill** (`agent_assets/skills/eval-chart-style/`):
  the chart-type + house-style policy that `analysis/eval_viz_theme.py` codifies
  for host plotly charts, rewritten as an Agent Skill for the sandbox coder —
  distribution-first chart selection (violin/ECDF/heatmap/forest/paired-slope,
  never a mean as a bar), the FAIL `#C0413B` / PASS `#5B7A99` semantic palette,
  human bin/number formatting, and leakage-demotion rules. Complements
  `nature-figure` (journal polish); the two divide chart-TYPE vs styling.
- **Bundled skills are now default-on for every figure-drawing agent flow**
  (`analysis/explorer.py`): `ExploratoryAnalysisAgent` injects the bundled
  skills into any bare `CliAgentConfig` on a skill-capable backend, so the
  fused pipeline and example scripts get them without wiring
  (`use_bundled_skills=False` opts out; explicit `skills=` is respected).
  The prompt hint is no longer opt-in ("you MAY invoke") — agents are told to
  apply the skills BY DEFAULT before plotting, with the non-interactive guard
  kept (never pause to ask; styling only).
- **codex now receives skills too** (`agent_assets/skills.py`,
  `eval_agent/cli_agent.py`): `SKILL_BACKENDS` gains `codex`; since codex has
  no `Skill` tool, `CodexAgent._install_skills` surfaces the vendored
  `.claude/skills/<name>/SKILL.md` files through the workdir's `AGENTS.md`
  (appending, never clobbering), and `_skills_hint` tells codex to read the
  vendored guides rather than invoke a tool. deco_hallu example
  `codegen_timeout_sec` 240→480 to absorb the skill read+apply overhead.

### Changed — M2 explorer adapts to arbitrary outcome shapes, not just FAIL/PASS

- **Outcome-adaptive explorer prompt** (`analysis/explorer.py`, `analysis/profile.py`):
  `ExploratoryAnalysisAgent`'s generated-code prompt used to hardcode a binary FAIL/PASS
  framing (class balance, fail-rate curves, "call the two groups FAIL and PASS")
  regardless of what the data actually was. The host now profiles the outcome
  column via the new `describe_outcome()` (`profile.py`) and classifies it as
  `binary` / `categorical` / `continuous` / `none`, and `_framing_block()` swaps
  in the matching framing + standard chart battery — including a genuinely
  unsupervised-EDA battery (missingness, distributions, correlation structure)
  when there is no recognizable outcome column at all. `profile_records()` gained
  an `outcome_col` override so callers with an arbitrarily-named target (e.g.
  `revenue`, `yield_pct`) can point at it explicitly instead of relying on the
  English name-heuristic list. `explore_records` / `explore_path` / `run_explore`
  / the `evalrx explore` and `evalrx-explore` CLIs all take a new
  `outcome_col` / `--outcome-col`. M1's diagnosis loop is unaffected — its
  records already carry a `label` column the heuristic finds automatically, so
  it still gets the same binary FAIL/PASS framing as before.

### Added/Changed — signal hygiene, descriptive analysis, tensor-level attention

- **Label-leak isolation (the deferred "leak-1" check)** (`eval_agent/stages/stats_tools.py`):
  `label_leak_score` / `isolate_label_leaks` detect per-case signals that
  *reconstruct* the FAIL label (a probe flag equal to the outcome) and route them
  to a new `StatsInput.sanity` lane, out of the tested family / e-BH multiplicity
  / candidate charts / hypothesis seeding. A leak is a **binary flag that ~equals
  the label** (best-split accuracy ≥ 0.985, ≥ 10 cases) — a *continuous* feature
  that perfectly separates the classes is legitimate discovery and is NOT flagged.
  Wired into `build_stats_input` / `build_stats_input_from_records` and the fused
  pipeline's confirm step, so `generated:probe1.false_detection` /
  `explored.probe1_positive` no longer get tested, charted, or "confirmed."

- **Descriptive analysis phase (validity deferred to confirm)**
  (`StatsAnalysisAgent.analyze(confirmatory=…)`, `VLDiagnoseLoop`,
  `reporting/compiler.py`): `run_analysis()` now runs M2 with the e-BH validity
  verdict DEFERRED (`StatsAnalysisReport.descriptive_only=True`, `corrected_rejections`
  marked deferred) — effect sizes + charts only. `run_confirm()` recomputes e-BH
  (`_finalize_confirmatory_stats`) and logs the confirmatory M2, so the dashboard
  shows supported/not-supported claims ONLY after confirmation. The compiler
  demotes every claim to descriptive in analysis-phase mode with a banner; the
  all-in-one `run()` path stays confirmatory and unchanged.

- **Richer per-case attention features + per-case map stack**
  (`analyzers/attention/relative_attn.py`): each case now also emits
  `attention_entropy`, `top1_share`, `center_offset`, `edge_mass` (diffuse-vs-spike,
  peripheral, positional-sink proxies) alongside max/mean/focus, and the full
  per-case spatial maps are stored (float16) in `artifacts["per_case_maps"]`.
  `prompt_contrast` now surfaces a non-tautological per-case `prompt_sensitivity`
  signal (answer instability across prompts, correctness-independent) — the
  tautological `fixed_by_*`/`broken_by_*` flags stay in artifacts.

- **`attention_decoding` — tensor-level omnibus** (`stats_tools.py`): a new M2 tool
  over the FULL per-case attention map (not a scalar reduction), answering "do
  FAIL and PASS attend differently anywhere?" — feature-agnostic, pure numpy,
  robust at features≫samples. Primary test is a two-sample **energy-distance
  permutation** test (more powerful than linear decoding at low n; sensitive to
  nonlinear / distributional differences), with a cross-validated linear-decoder
  AUC reported alongside as an interpretable companion. Reads
  `StatsInput.per_case_vectors`, runs as a mandatory global/omnibus tool in M4,
  and is added to `default_plan` when map vectors exist. On the deco_hallu slice
  the energy test flips the verdict from inconclusive (CV-AUC 0.42) to a real
  finding (energy-distance D=1.88, permutation p=0.018) — the maps differ
  distributionally even though no linear boundary separates them.

### Fixed — analysis-phase dashboard rendering

- **Stale confirm runs no longer leak verdicts into the analysis view**
  (`analysis/dashboard.py`): `load_loop_story` merged events from *every*
  `logs*/` dir, so a directory holding both a descriptive `logs_analysis/` run
  and a stale all-in-one `logs_m2_5/` run would resurrect the old surgeries +
  supported/not-supported verdicts on top of the descriptive run. It now keeps
  the shared M1 probe log plus only the **single most-recent M2+ arc** (by
  mtime), so an analysis-phase directory renders descriptively without a symlink
  workaround.
- **Analysis phase shows candidate signals descriptively** (`analysis/dashboard_app.py`):
  when the loaded run is analysis-only (`_story_is_descriptive`: every M2
  `descriptive_only`, no surgery), evidence cards render a **"Descriptive"**
  badge ranked by |effect| instead of mapping the explorer's `reject` flags to
  "Supported"/"Not supported", the method card drops the e-BH/"tested signals
  survived" framing, and an "Analysis phase" banner orients the reader. The
  explorer's per-recipe `reject` is not confirmation.
- **Scatter tables with real-named columns no longer crash** (`_resolve_scatter_axes`):
  the explorer now writes scatter CSVs with real signal columns
  (`attention_entropy, center_offset, outcome`); the dashboard assumed legacy
  `x`/`y` columns and fell back to literal `"x"`/`"y"`, raising plotly's
  `Value of 'x' is not the name of a column`. Axis resolution now prefers the
  report's recovered names, then the CSV's own non-outcome columns, and skips
  cleanly when two value axes can't be formed.

### Added — decoupled analysis vs. confirm+fix

- **`VLDiagnoseLoop.run_analysis()` + `VLDiagnoseLoop.run_confirm()`**
  (`eval_agent/loop.py`): split the diagnosis pipeline so the analysis
  dashboard can be produced *before* hypotheses are confirmed. `run_analysis()`
  runs **M1 → M2 → M3** (the same rigorous e-BH stats + charts, then *propose*
  hypotheses) and stops — the returned `VLDiagnoseReport` carries
  `all_hypotheses` (proposed, unconfirmed) and `final_stats_report`, with
  `all_test_results` / `verified_hypotheses` empty (`stopped_by="analysis_complete"`).
  `run_confirm(data, hypotheses, stats_report=...)` runs **M4** on those
  hypotheses — typically reloaded via `hypothesis_from_dict` and confirmed
  against the *exact* M2 report the dashboard showed (regenerated from the
  frozen M1 when omitted) — then feeds `run_m5` / `run_fix` as before. The
  shared per-stage helpers (`_do_m1/_do_m2/_do_m3/_do_m4`) are factored out of
  `run()`, whose behavior is unchanged. The dashboard renders proposed
  hypotheses without M4/M5/Fix verdicts and gains them once the confirm phase's
  log dir is present.

- **deco_hallu decoupled scripts** (`examples/diagnosis_loops/deco_hallu/`):
  `run_analysis.py` (GPU-free: replay M1 → M2 stats/charts → M3 propose →
  dashboard, persisting `outputs/analysis/{proposed_hypotheses.json,
  analysis_state.pkl}`) and `run_confirm_fix.py` (reload those artifacts → M4
  confirm → M5 + tiered Fix), with matching `run_analysis.sh` /
  `run_confirm_fix.sh` wrappers. The shared frozen-M1 `ReplayProbeAgent` and a
  GPU-free `FrozenModel` stub now live in `run.py`. The one-shot `run_m2-5.py`
  path is unchanged.

### Added — run output ownership & tiered repair

- **`RunContext`** (`eval_agent/run_context.py`): single owner of a diagnosis
  run's output directory, replacing the old per-example pattern of
  hand-written report files, `RunLogger` buried under a `logs/` subdir, and
  M5 sandboxes living in ephemeral temp dirs deleted on success. Owns
  `report/`, `figures/`, `artifacts/`, `prompts/`, `experiments/`, `tools/`,
  `workspace/`, `fixes/`, plus `manifest.json` and an auto-generated
  `README.txt`. `write_diagnose_report(report, cases, discovery=...)` writes
  the standard `report/` deliverables, duck-typed across `VLDiagnoseReport`
  and `AutoDiagnoseReport`. Migrated all 11 VL examples + `nl_runner`'s
  codegen template off the old `RunLogger(run_dir / "logs")` convention.

- **Per-trial output folders** (`RunContext.new_trial()` / `Trial`): each
  `FixAgent` candidate and M5 `ExperimentWriter` experiment now gets its own
  lazily-created, numbered folder (`fixes/03_widen_crop/`,
  `experiments/01_...`) holding its generated code, the sandbox it ran in,
  judge prompt/output, `record.md`, and `result.json` — instead of scattering
  those across `tools/` / `workspace/` / `fixes/` and re-correlating by
  filename slug. A discarded/deduped candidate leaves no folder on disk; a
  gap in the numbering means "proposed, then discarded."

- **`relative_attention` overlay heatmaps** (`analyzers/attention/relative_attn.py`):
  `RelativeAttentionResult.overlay()` / `.save_overlay()` / `.image_overlays()`
  alpha-blend each spatial map onto its representative case image (CAM-style),
  resolving lazy `Inputs.image` paths/URLs the same way the model's forward
  pass did. `RunLogger` picks this up via a duck-typed `image_overlays()` hook
  on `Result`, so overlay PNGs land in `figures/` alongside the bare heatmaps
  and reach the multimodal judge the same way.

- **`run_log.jsonl` schema_version**: every event now carries a `schema_version`
  (int), bumped only when an existing event's fields are renamed, removed, or
  change meaning, so downstream parsers can detect breaking changes without
  guessing from `evalrx_version`.

- **`run_log.jsonl` schema_version 2 — M2 stats payloads externalized above
  4 KB**: `analysis`'s `stats_tool_results`/`stats_results`/`stats_plan`/
  `corrected_rejections` no longer inline unboundedly — once the serialized
  value exceeds 4 KB it's written to `artifacts/c{cycle}_m2_{field}.json` and
  the JSONL line carries `{"path", "n_items", "bytes"}` instead, matching how
  every other heavy field (judge I/O, M1 artifacts) is already handled.
  Typical small runs are unaffected. Also: `RunLogger._codegen_seq` (the
  per-cycle codegen filename counter) now increments under a lock.

- **`run_start` provenance — dataset + code version**: the first
  `run_log.jsonl` event now also records `data_fingerprint` (an
  order-independent SHA-1 over the case batch, so two runs can be confirmed to
  use the same data) and `label_distribution` (the base PASS/FAIL/UNKNOWN
  counts the whole diagnosis is conditioned on) alongside the existing
  `n_cases`. `git_commit` now falls back to the `EVALRX_GIT_COMMIT` env var
  when the `git` CLI is unavailable, so the code-version provenance is no longer
  silently dropped inside the example Docker images (which ship no git). The
  `eval_agent` compose file forwards `EVALRX_GIT_COMMIT`.

- **Published JSON Schema for `run_log.jsonl`** (`eval_agent/log_schema.py` +
  shipped `run_log.schema.json`): the log event format is now a machine-readable
  contract (Draft 2020-12), not just a docstring + an opaque `schema_version`
  int. `build_schema()` generates it from the stdlib (no new core dependency —
  the light install is preserved); `load_schema()`, `validate_event()` and
  `iter_log_errors()` validate logs (needing the optional `jsonschema` dev dep).
  The schema is permissive (pins the envelope, per-event required fields and
  core types; allows additive fields). A contract test drives every `RunLogger`
  event type and asserts the real output conforms, so the schema can't silently
  drift from the producer. Opt-in `EVALRX_VALIDATE_LOG=1` makes `RunLogger`
  self-check each event and warn (never raise) on a violation.

- **`self_consistency` records its sampling config**: the analyzer's findings
  now include `gen_kwargs` (the kwargs passed to `model.generate`, temperature
  above all). The consistency score is uninterpretable without it — a low score
  at temperature 0 is a real defect, the same score at 1.0 is expected — so the
  parameter the measurement is conditioned on now travels with it into the
  `probe` event. Empty dict means the model's own `generate()` defaults.

- **`FixAgent.max_repair_rounds`** (`eval_agent/stages/fix_agent.py`, from the
  `jiaqiliu` merge): feedback-driven multi-round propose→validate within one
  fix tier. After a round where nothing validates, per-candidate results are
  summarised and fed back to the judge/coder, which proposes a *different*
  strategy — never re-running an identical candidate (candidate dedup via
  `FixAgent._signature`), never raising the tier automatically.

- **`examples/diagnosis_loops/deco_hallu/`** (from the `jiaqiliu` merge): POPE hallucination
  slice example with a no-free-lunch guard.

### Fixed

- **Path-doubling in coded fix/M5 sandboxes**: `RunContext.root`,
  `ExperimentSandbox.workdir`, and `run_coded_pipeline`'s workdir are now
  resolved to absolute paths. A relative `run_dir` (the common case for
  examples) previously made every coded fix/M5 subprocess resolve its own
  script path a second time relative to its new cwd and fail with
  `FileNotFoundError`.
- **`cli_agent.py` venv-PATH fix** (from the `jiaqiliu` merge): spawned CLI
  coding agents now use the same Python interpreter as the loop.

### Changed

- Default `max_cases` raised (32→128) on several white-box analyzers, sized
  for enriched/stratified batches (from the `jiaqiliu` merge).
- Removed the canned `attention_guided_crop` L3a primitive — superseded by
  the L2 coded pipeline's `model_attend()` bridge, since reads need no
  privileged model handle and now go through the agent-authored sandboxed
  path instead.

### Added — experiment infrastructure (ported from AutoResearchClaw)

- **`ExperimentGitManager`** (`eval_agent/git_manager.py`): git-native run versioning.
  Each resolved diagnosis run is committed on branch `eval/{run_id}`; unresolved runs
  are discarded with `git reset --hard HEAD`.  Auto-detected when `run_dir` is inside
  a git repository.

- **`EvolutionStore`** (`eval_agent/evolution.py`): append-only JSONL store for
  cross-run lessons.  Lessons are weighted by a 30-day half-life exponential decay.
  `extract_lessons(report)` derives lessons from `AutoDiagnoseReport` automatically.
  `build_overlay(category)` formats the top-k lessons as a prompt injection string.

- **`JsonlStore`** (`eval_agent/store.py`): durable JSONL-backed implementation of the
  `Store` interface.  Hypotheses are fully round-tripped via `hypothesis_to_dict` /
  `hypothesis_from_dict` and survive process restarts.

- **`create_sandbox` factory** (`eval_agent/factory.py`): `SandboxFactoryConfig(mode=...)`
  dispatches to `ExperimentSandbox` (subprocess, default) or `DockerSandbox` (with
  graceful fallback when Docker is unavailable).

- **`ExperimentSandbox.run_project()`** (`eval_agent/sandbox.py`): multi-file project
  execution.  Path traversal protection (pre-copy syntax check + post-copy symlink
  resolve).  Immutable `experiment_harness.py` injected before execution; projects
  cannot overwrite it.  Numbered `_project_{N}` dirs (thread-safe).  Cleanup-on-success
  policy (failure artefacts preserved for debugging).  `SandboxProtocol` structural type
  for transparent backend substitution.

- **`experiment_harness.py`**: immutable evaluation harness (time budget, NaN-guarded
  metric reporting, `results.json` persistence) injected into every sandbox project.

- **`Hypothesis.to_dict` / `from_dict`** (`eval_agent/hypothesis.py`): serialization
  helpers used by `JsonlStore` and loop checkpointing.

- **Multi-phase `ExperimentWriter`** (`eval_agent/experiment_writer.py`): full port of
  AutoResearchClaw's `CodeAgent`.  Six opt-in phases:
  1. Blueprint — YAML spec with file list, per-file pseudocode, and dependency order.
  2. Sequential generation — files generated in dependency order; each prior file
     summarised by AST-based CodeMem for context injection.
  3. Hard validation — AST parse; critical issues (SyntaxError, missing `__main__` guard,
     unresolvable cross-file imports) trigger targeted repair.
  4. Exec-fix loop — parse traceback to identify failing file/line; targeted ±30-line
     context repair; falls back to full-file repair.
  5. Tree search (opt-in) — explore multiple blueprint variants, score by metrics.
  6. Review dialog (opt-in) — coder-reviewer LLM exchange; reverts if run degrades.
  `result.code` always equals `result.files["main.py"]` for backward compatibility.
  Case images are saved as JPEG files in the sandbox workdir and referenced in the
  codex prompt via `image_path` in `cases.json`.

- **Run-directory infrastructure** (`eval_agent/loop.py`): `AutoDiagnoseLoop` now
  accepts `run_dir`, `git_manager`, and `evolution_store` parameters.
  - Atomic checkpoint writes (temp+rename) to `run_dir/checkpoint.json` after every cycle.
  - Heartbeat writes to `run_dir/heartbeat.json` (pid, last_cycle, timestamp).
  - `AutoDiagnoseLoop.resume(run_dir, model, data)` classmethod reads the checkpoint
    and skips already-completed cycles.
  - `EvolutionStore` auto-created under `run_dir/evolution/` when `run_dir` is set.
  - `ExperimentGitManager` auto-detected from `run_dir` when inside a git repo.

- **VLM image-attention rule** (`eval_agent/analysis.py`): `AnalysisModule` derives
  `image_token_attention_ratio` from `top_attended_tokens` in attention findings.
  Fires a `medium`-severity finding when the ratio is below 0.05 — indicating the VLM
  is ignoring image tokens in favour of structural text tokens.

- **Diagnosis fallback** (`eval_agent/diagnosis.py`): when the LLM judge returns
  `NO_ISSUE` but M2 findings include medium-or-higher severity anomalies, `DiagnosisAgent`
  automatically generates one hypothesis per finding.  Prevents self-diagnosis bias when
  the judge is the same model under test.

- **38 new infrastructure tests** (`tests/test_eval_agent/test_infrastructure.py`):
  git manager, sandbox entry-point validation, `run_project`, harness injection,
  cleanup policy, `JsonlStore` roundtrip, `EvolutionStore` time-decay, `extract_lessons`,
  sandbox factory, `ExperimentWriterResult` backward compat, `AutoDiagnoseLoop` run_dir
  lifecycle, checkpoint/heartbeat/resume.

- **`examples/qwen_loop/`**: end-to-end `AutoDiagnoseLoop` example on Qwen3-VL-4B
  with a real (or synthetic fallback) image.  `VerboseRunLogger` mirrors each M1/M2/M3/M5
  event to stdout as it happens.  Docker Compose with CUDA 12.4 wheels, GPU selection,
  host codex binary mount, and `./outputs/` volume.

### Added
- `ModelSpec` / `Backend` / `compose()` architecture — identity separate from runtime.
- 14 model specs registered: Qwen3/Qwen2.5/Qwen2 (LLM + VLM), DeepSeek-V3, Llama 3.1, Gemma 3, GLM-4, Kimi-VL, Llama-4-Scout, Step-1o.
- Capability enum extended: `LOGPROBS`, `TOOL_CALLS` (split from `LOGITS`).
- `Agent` — backend-agnostic tool-calling loop over any model with `GENERATE + TOOL_CALLS`.
- `ToolCallCodec` — OpenAI native and Qwen/Hermes text codecs.
- `evalrx.wrap()` — captum-style on-ramp for any already-loaded HF model.
- Attention analyzers: `AttentionAnalyzer`, `AttentionRolloutAnalyzer`, `AttentionSinkAnalyzer`, `RelativeAttentionAnalyzer` (arXiv:2502.17422).
- Perturbation analyzers: `RISEAnalyzer`, `MMSHAPAnalyzer` (arXiv:2212.08158), `VLSHAPAnalyzer`.
- Uncertainty analyzers: `TokenEntropyAnalyzer`, `LogprobEntropyAnalyzer`, `SelfConsistencyAnalyzer`, `VerbalizedConfidenceAnalyzer`.
- Hallucination analyzers: `POPEAnalyzer` (arXiv:2305.10355), `CHAIRAnalyzer` (arXiv:1809.02156); stubs for OPERA and VCD.
- Lens analyzers: `LogitLensAnalyzer`; stub for `TunedLensAnalyzer`.
- Attribution stubs: `GradCAMAnalyzer`, `GenericAttentionExplainability`.
- Patching stub: `CausalTraceAnalyzer`.
- Geometry analyzers: `LinearCKAAnalyzer`; stub for `LinearProbeAnalyzer`.
- Agent analyzers: `LoopDetectAnalyzer`, `IgnoredObsAnalyzer`, `FirstErrorJudgeAnalyzer`, `CounterfactualAnalyzer`.
- Datasets: `PureQADataset`, `WebSearchQADataset`, `GUIOSDataset` → `CaseBatch`.
- Stats: `compare()` / `compare_multiple()` — effect size, clustered-bootstrap CI, e-value, BH correction.
- `eval_agent`: `EvalOrchestrator`, `PreregisteredHypothesis`, `SelfEvolveLoop` (interfaces in place, LLM proposer in Stage 2).
- CI: GitHub Actions matrix (Python 3.10/3.11/3.12) with ruff + mypy + pytest.
- PyPI trusted publishing (OIDC) release workflow.

## [0.1.0] — 2026-07-10 (evalvitals)

Initial alpha. Core contracts (`Model`, `Analyzer`, `Result`, `FailureCase`, registry, pipeline, experiment).
