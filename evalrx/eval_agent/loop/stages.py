"""The stages of a diagnosis run: M1 probe, explore, M2 stats, M3 diagnosis, M4 test.

:class:`Stages` runs one stage at a time and records it (run log, contract
payloads, timings). It holds the stage dependencies only — the model, the
protocol, the agents, the store, the logger — never the loop; the loop builds
one per run (:meth:`~evalrx.eval_agent.loop.diagnose.VLDiagnoseLoop.stages`)
and a policy decides which stage runs next. :class:`StageMemory` is what
outlives one run on the same loop (the explorer notes M3 and the fix stage
read, the default M3 agent, the token count).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from evalrx.eval_agent.loop.metadata import (
    _log_generated_tools,
    _make_intervention_result_from_test,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from evalrx.eval_agent.store import Store

logger = logging.getLogger(__name__)


@dataclass
class StageMemory:
    """What outlives one run on the same loop."""

    #: Explorer notes M3 is shown: a Step-1 ``explore_report`` or the latest
    #: in-cycle explore step. The fix stage reads it too.
    explore_context: Any = None
    #: The default DiagnosisAgent, once built (when none was configured).
    diagnosis_agent: Any = None
    #: Judge tokens spent in the current run (reset at each run's start).
    tokens_used: int = 0


@dataclass
class Stages:
    """Runs and records one stage at a time. Built by the loop for each run."""

    model: Any
    protocol: Any
    probe_agent: Any
    stats_agent: Any
    hypothesis_tester: Any
    store: "Store"
    run_logger: Any
    emitter: Any
    memory: StageMemory
    diagnosis_agent: Any = None
    diagnosis_retries: int = 0
    explorer: Any = None
    explore_dir: "Path | None" = None
    explore_question: str = ""
    signal_recipes: list[Any] = field(default_factory=list)
    bridge_analyzer_name: str = "explored"
    #: detail of the last :meth:`test_on_holdout` call: ``analyzers`` pinned,
    #: ``not_rerun`` (analyzer -> reason) and ``family`` (size of the correction family)
    last_holdout: dict[str, Any] = field(default_factory=dict)

    def _emit(self, name: str, build: "Any") -> None:
        """Emit one stage payload; never raises into the pipeline."""
        if self.emitter is not None:
            self.emitter.emit(name, build)

    def bridge_signals(self, probe_results: "dict[str, Any]", data: "Any | None") -> None:
        """Compile pre-registered signal recipes into a synthetic analyzer Result
        and inject it into *probe_results* so M2/M3/M4 see the bridged composite
        signals through the standard findings["per_case"] contract. No-op when no
        recipes are configured. Never raises into the loop."""
        if not self.signal_recipes:
            return
        # Never silently overwrite a real analyzer that already used this key.
        name = self.bridge_analyzer_name
        if name in probe_results:
            base, n = name, 1
            while name in probe_results:
                name, n = f"{base}_bridge{n}", n + 1
            logger.warning(
                "bridge analyzer name %r collides with a real analyzer; "
                "injecting under %r instead", base, name,
            )
        try:
            from evalrx.analysis.operationalize import bridge_recipes_to_result

            synth = bridge_recipes_to_result(
                self.signal_recipes, probe_results, data,
                model_repr=repr(self.model),
                analyzer_name=name,
            )
        except Exception as exc:  # bridging must never sink the loop
            logger.warning("signal bridge failed: %s", exc)
            return
        if synth is None:
            return
        probe_results[name] = synth
        self.store.add_result(synth)
        # The bridged signals ARE the discovered candidates — they must be tested,
        # not optional. The plan caps at the stats agent's max_signal_tools and
        # appends bridged signals LAST, so a low cap silently drops them. Raise the
        # cap to cover the expanded family (more multiplicity = more conservative,
        # never less — e-BH still controls FDR over whatever is tested).
        agent = getattr(self, "stats_agent", None)
        if agent is not None and hasattr(agent, "_max_signal_tools"):
            try:
                from evalrx.analysis.stats_tools import build_stats_input

                n_signals = len(build_stats_input(probe_results, data).per_case)
                current = getattr(agent, "_max_signal_tools", None)
                if current is not None:
                    agent._max_signal_tools = max(int(current), n_signals)
            except Exception as exc:  # never let the cap-bump break the loop
                logger.debug("bridge: could not raise stats signal cap: %s", exc)
        logger.info(
            "bridged %d signal row(s) into M2 as analyzer %r",
            len(synth.findings.get("per_case", [])), name,
        )

    def diagnosis_agent_or_default(self) -> "Any":
        """M3's agent: the configured one, else a default DiagnosisAgent built once
        per loop (built lazily: DiagnosisAgent() raises without its judge's
        credentials even when M3 never runs)."""
        if self.diagnosis_agent is not None:
            return self.diagnosis_agent
        if self.memory.diagnosis_agent is None:
            from evalrx.eval_agent.stages.diagnosis import DiagnosisAgent

            self.memory.diagnosis_agent = DiagnosisAgent()
        return self.memory.diagnosis_agent

    def probe(
        self, cycle: int, data: "Any", all_hypotheses: "list[Any]",
        timings: "dict[str, float]", *, log: bool = True,
        analyzers: "list[str] | None" = None,
        analyzer_params: "dict[str, dict[str, Any]] | None" = None,
    ) -> "tuple[dict[str, Any], list]":
        """M1: protocol-guided probing + signal bridge.

        Returns ``(probe_results, artifact_pngs)``; ``probe_results`` is empty
        when M1 produced nothing (caller decides whether to stop). When
        ``log`` is False the probe events are not written — used by
        :meth:`run_confirm` when it only needs to regenerate the stats the
        tester reads (M1/M2 already belong to the analysis phase's log).

        ``analyzers`` / ``analyzer_params`` name the probes and their arguments
        explicitly, bypassing selection (see :meth:`ProbeAgent.probe`); the
        agentic loop's ``run_probe`` tool passes them through."""
        prior_modes = list(dict.fromkeys(
            h.predicted_failure_mode for h in all_hypotheses
            if getattr(h, "predicted_failure_mode", None)
        ))
        # Named calls run exactly what was named (no cap, no backfill).
        named: dict[str, Any] = {"analyzers": analyzers, "exact": True} if analyzers is not None else {}
        if analyzer_params:
            named["analyzer_params"] = analyzer_params
        _t0 = time.monotonic()
        probe_results = self.probe_agent.probe(
            self.model,
            data,
            protocol=self.protocol,
            prior_hypotheses=all_hypotheses or None,
            hint_failure_modes=prior_modes or None,
            **named,
        )
        _dt = time.monotonic() - _t0
        timings["m1"] = timings.get("m1", 0.0) + _dt
        artifact_pngs: list = []
        if log and self.run_logger:
            artifact_pngs = self.run_logger.log_probe(
                cycle, probe_results, schema=self.probe_agent.last_schema,
                cases=data,
                judge_prompt=getattr(self.probe_agent, "last_selection_prompt", ""),
                judge_raw=getattr(self.probe_agent, "last_selection_raw", ""),
                duration_sec=_dt,
            ) or []
            _log_generated_tools(self.run_logger, cycle, "m1_probe", self.probe_agent)
        self._emit_m1(cycle, probe_results, data, _dt)
        if not probe_results:
            return {}, []
        for r in probe_results.values():
            self.store.add_result(r)
        # Operationalization bridge: pre-registered recipes -> synthetic
        # "explored" analyzer Result (no-op when none configured).
        self.bridge_signals(probe_results, data)
        return probe_results, artifact_pngs

    def _emit_m1(self, cycle: int, probe_results: "dict[str, Any]", data: "Any",
                 duration_sec: float) -> None:
        """Emit M1's ProbeOutput, including how analyzer routing was decided.

        The three modality sets are recorded separately because they can differ
        and the difference is the diagnosis: an omni model on an audio benchmark
        declares four modalities, fills one, and is routed on one.
        """
        if self.emitter is None:
            return
        from evalrx.contract.emit import from_probe_results
        from evalrx.core.case import probed_modalities

        selector = self.probe_agent.selector if hasattr(self.probe_agent, "selector") else None
        declared = sorted(getattr(self.model, "modalities", frozenset({"text"})) or {"text"})
        probed = sorted(probed_modalities(data))
        routed = sorted(
            selector.routed_slots(self.model, data) if selector is not None else probed
        )
        # Trajectories in the batch, not declared TOOL_CALLS: the api backend
        # reports tool_calls for every chat model, which made a single-turn text
        # run record itself as an agent run.
        from evalrx.eval_agent.stages.probe import _carries_trajectories

        is_agent = bool(data is not None and _carries_trajectories(data))
        self._emit(f"c{cycle}.m1", lambda: from_probe_results(
            probe_results,
            trace_id=self.emitter.trace_id, cycle=cycle, model=self.model,
            model_modalities=declared, probed_modalities=probed, routed_on=routed,
            is_agent=is_agent,
            selector="llm_judge" if getattr(self.probe_agent, "judge", None) else "static_strategy",
            generated=list(getattr(self.probe_agent, "generated_probes", []) or []),
            failed_analyzers=dict(getattr(self.probe_agent, "_failed_analyzers", {}) or {}),
            duration_sec=duration_sec,
        ))

    def explore_out_dir(self) -> "Path | None":
        """Where the explore step persists its report/tables/figures.

        Explicit ``explore_dir`` wins. Otherwise it is derived from the run
        logger so the files land INSIDE the run, beside the log, where the
        report reader looks (``reporting.run_data``: ``<logs>/explore``, else a
        sibling ``explore/``):

        - a :class:`~evalrx.eval_agent.runlog.context.RunContext`-backed logger
          → ``ctx.explore_dir``, an ephemeral tree under ``ctx.runtime_root``
          (captured into ``M2/log.json`` and deleted at ``finalize()``;
          writing straight to ``<ctx.root>/explore`` would leak real files
          outside the JSON-only run artifact);
        - a standalone ``RunLogger("<run>/logs")`` / ``logs_confirm`` … →
          ``<run>/explore`` (a sibling of the ``logs*/`` dir, the llm_benchmark
          layout — under the log dir it would be two levels down for a
          ``logs_confirm/`` carrier log and the report would miss it);
        - any other standalone run dir → ``<run_dir>/explore``.

        ``None`` (nothing persisted, context in memory only) without a logger."""
        if self.explore_dir is not None:
            return self.explore_dir
        if self.run_logger is None:
            return None
        ctx = getattr(self.run_logger, "_context", None)
        if ctx is not None and hasattr(ctx, "explore_dir"):
            return ctx.explore_dir
        run_dir = getattr(self.run_logger, "run_dir", None)
        if run_dir is None:
            return None
        run_dir = Path(run_dir)
        if run_dir.name.startswith("logs"):
            return run_dir.parent / "explore"
        return run_dir / "explore"

    def explore(
        self, cycle: int, probe_results: "dict[str, Any]", data: "Any",
        timings: "dict[str, float]", *, log: bool = True, question: str | None = None,
    ) -> "Any | None":
        """Optional in-cycle explore step: free-form EDA over M1's per-case table.

        Runs between M1 and M2 when an ``explorer`` is configured. The explorer
        sees exactly what M2 sees — ``build_stats_input`` → ``per_case_to_records``
        (M1 analyzer per-case signals + PASS/FAIL labels) — writes tables and
        chart specs, and the host renders the charts. The result feeds:

        - M3, as an :class:`~evalrx.eval_agent.stages.diagnosis.ExploreContext`
          (observations / rendered charts / caveats — descriptive, UNCONFIRMED,
          used only to decide WHICH hypotheses to propose);
        - the report, via ``exploratory_report.json`` + ``tables/`` +
          ``figures/`` under :meth:`explore_out_dir` (one directory, rewritten
          each cycle — it always holds what the *latest* M3 was shown; the
          per-cycle ``explore`` run-log events keep every cycle's counts and
          observations).

        It never touches M2's confirmatory family, M4, or the fix gate: the
        explorer's candidate-signal verdicts are host-adjudicated IN-SAMPLE
        (labelled so) and dropped from the M3 context by construction. Held-out
        confirmation of explorer recipes is the fused pipeline's job, not this
        step's. Best-effort: any failure logs a warning and returns ``None`` —
        an explorer outage must not cost the M2/M3 that already have their data.

        Returns the explorer report (or ``None``)."""
        if self.explorer is None:
            return None
        from evalrx.analysis.operationalize import per_case_to_records
        from evalrx.analysis.stats_tools import build_stats_input
        from evalrx.eval_agent.stages.diagnosis import ExploreContext

        _t0 = time.monotonic()
        report: Any = None
        out_dir = self.explore_out_dir()
        try:
            inp = build_stats_input(probe_results, data)
            records = per_case_to_records(inp.per_case, inp.labels)
            if not records:
                logger.info("explore: M1 produced no per-case signals — skipping.")
                return None
            question = question or self.explore_question
            if not question:
                from evalrx.eval_agent.prompts.explore_step import default_explore_question

                question = default_explore_question(self.protocol)
            report = self.explorer.explore_records(
                records, question=question, outcome_col="label",
            )
            # Host firewall: recompute every candidate verdict from sufficient
            # statistics with the M2 core (in-sample here — labelled as such so
            # nothing downstream mistakes it for a held-out result).
            try:
                from evalrx.analysis.adjudicate import adjudicate_report

                adjudicate_report(report, split_label="in_sample")
            except Exception as exc:  # adjudication is a verdict layer, not the data
                logger.warning("explore: host adjudication failed: %s", exc)
            if out_dir is not None:
                from evalrx.analysis.explore_run import write_report_artifacts

                # Renders chart specs from the copied tables/ CSVs, so the
                # persisted report carries each chart's absolute figure_path —
                # the PNGs M3 is shown and the report displays.
                write_report_artifacts(report, out_dir)
            ctx = ExploreContext.from_report(
                report.to_dict() if hasattr(report, "to_dict") else None
            )
            if ctx is not None:
                ctx.source = "loop_explorer"
                self.memory.explore_context = ctx
            elif getattr(report, "ok", False):
                logger.info("explore: report carried no observations/charts — "
                            "M3 keeps its previous explore context.")
        except Exception as exc:  # the explorer must never sink the loop
            logger.warning(
                "explore step failed at cycle %d (%s) — M2/M3 continue without "
                "explorer notes.", cycle, exc,
            )
        _dt = time.monotonic() - _t0
        timings["explore"] = timings.get("explore", 0.0) + _dt
        if log and self.run_logger is not None:
            try:
                self.run_logger.log_explore(
                    cycle, report, out_dir=out_dir, duration_sec=_dt,
                )
            except Exception as exc:  # logging must never break the run
                logger.warning("explore: could not log the explore event: %s", exc)
        return report

    def analyze(
        self, cycle: int, probe_results: "dict[str, Any]", data: "Any",
        artifact_pngs: "list", timings: "dict[str, float]", *, log: bool = True,
        confirmatory: bool = True, family_of: "list[Any] | None" = None,
    ) -> "Any":
        """M2: protocol-aware rigorous stats analysis (effect sizes + charts).

        ``confirmatory=False`` defers the e-BH validity verdict (the analysis
        phase shows distributions only); the confirm phase recomputes it.
        ``family_of`` (hypotheses fixed before this data was seen) narrows the
        correction to the results their tests read, before the report is logged
        (:func:`correct_over_designated`)."""
        _t0 = time.monotonic()
        stats_report = self.stats_agent.analyze(
            probe_results,
            model_name=repr(self.model),
            protocol=self.protocol,
            data=data,
            extra_figures=artifact_pngs,
            confirmatory=confirmatory,
        )
        if family_of and confirmatory:
            correct_over_designated(self.hypothesis_tester, family_of, stats_report)
        _dt = time.monotonic() - _t0
        timings["m2"] = timings.get("m2", 0.0) + _dt
        self._record_stats(cycle, stats_report, _dt, log=log)
        return stats_report

    def _record_stats(self, cycle: int, stats_report: "Any", duration_sec: float, *,
                      log: bool = True, emit: bool = True) -> None:
        """Write one M2 report to the run log and, with *emit*, as the cycle's contract payload."""
        if log and self.run_logger:
            self.run_logger.log_analysis(cycle, stats_report, duration_sec=duration_sec)
            _log_generated_tools(self.run_logger, cycle, "m2_stats", self.stats_agent)
        if emit and self.emitter is not None:
            from evalrx.contract.emit import from_stats_report

            self._emit(f"c{cycle}.m2", lambda: from_stats_report(
                stats_report, trace_id=self.emitter.trace_id, cycle=cycle,
                raw_results_ref=f"contract/c{cycle}.m1.json", duration_sec=duration_sec,
            ))

    def diagnose(
        self, cycle: int, stats_report: "Any", prior_cycles: "list[Any]",
        timings: "dict[str, float]", *, log: bool = True,
        failure_modes: "Any | None" = None, cases: "Any | None" = None,
    ) -> "Any | None":
        """M3: hypothesis generation. Returns the diagnosis result, or ``None``
        when M3 could not run (judge unavailable / timeout / quota) — the caller
        stops gracefully on ``None`` (regression guard: an M3 timeout must not
        kill the whole run after M1+M2 succeeded). Also accrues token usage.

        ``failure_modes`` (optional clustered ``FailureModeReport``) is passed
        through to the diagnosis agent only when it accepts the parameter —
        ``None`` (the default, always the case for ``VLDiagnoseLoop``) adds
        nothing to the prompt and costs no extra call."""
        _t0 = time.monotonic()
        for attempt in range(self.diagnosis_retries + 1):
            try:
                diag_agent = self.diagnosis_agent_or_default()
                diag = _diagnose_with_optional_context(
                    diag_agent, stats_report, prior_cycles, self.memory.explore_context,
                    failure_modes, cases=cases,
                )
                break
            except Exception as exc:
                retrying = attempt < self.diagnosis_retries
                error = f"{type(exc).__name__}: {exc}"
                logger.warning("M3 attempt %d failed (%s); retrying=%s",
                               attempt + 1, error, retrying)
                if self.run_logger is not None:
                    # A JudgeError carries what the judge was asked and answered.
                    for call in (e.record() for e in getattr(exc, "exchanges", ())):
                        self.run_logger.log_model_exchange(
                            "M3", cycle=cycle, role=call["role"], operation=call["operation"],
                            inputs=call["inputs"], output=call["output"], error=call["error"],
                            duration_sec=call["duration_sec"], metadata=call["metadata"],
                        )
                    self.run_logger.log_model_exchange(
                        stage="M3", cycle=cycle, role="diagnosis", operation="diagnose",
                        inputs=None, output=None, error=error,
                        metadata={"attempt": attempt + 1, "retrying": retrying},
                        duration_sec=time.monotonic() - _t0,
                    )
                if not retrying:
                    timings["m3"] = timings.get("m3", 0.0) + time.monotonic() - _t0
                    return None
        _dt = time.monotonic() - _t0
        timings["m3"] = timings.get("m3", 0.0) + _dt

        _tok = getattr(diag, "tokens_used", None)
        if _tok is None:
            _tok = max(1, len(diag.raw_judge_output) // 4)
        self.memory.tokens_used += _tok

        if log and self.run_logger:
            # Log only the figures that actually existed (the same existence
            # filter M3 applies) so the audit trail reflects what the judge saw.
            _explore_figs = None
            if self.memory.explore_context is not None:
                from pathlib import Path as _P

                _explore_figs = [
                    f for f in self.memory.explore_context.figure_paths if _P(f).exists()
                ]
            self.run_logger.log_diagnosis(
                cycle, diag, duration_sec=_dt, explore_figures=_explore_figs or None
            )
        if self.emitter is not None:
            from evalrx.contract.emit import from_diagnosis

            self._emit(f"c{cycle}.m3", lambda: from_diagnosis(
                diag, trace_id=self.emitter.trace_id, cycle=cycle, duration_sec=_dt,
            ))
        return diag

    def test_hypotheses(
        self, cycle: int, hypotheses: "list[Any]", stats_report: "Any",
        data: "Any", timings: "dict[str, float]", *, log: bool = True,
        split_label: "str | None" = None, not_rerun: "dict[str, str] | None" = None,
    ) -> "list[Any]":
        """M4: statistical test + protocol consistency for each hypothesis,
        writing the verdict back onto ``hypothesis.status``.

        ``split_label`` tags each result's evidence with which data split the
        test read (``"confirm_holdout"`` for the held-out pass) BEFORE the
        result is logged, so the marker reaches the run log too. ``not_rerun``
        (analyzer -> reason, the held-out pass) does the same for a result whose
        designated signal has no value because its analyzer gave none here."""
        _t0 = time.monotonic()
        test_results = self._run_tests(hypotheses, stats_report, data, split_label, not_rerun)
        _dt = time.monotonic() - _t0
        timings["m4"] = timings.get("m4", 0.0) + _dt
        self._record_tests(cycle, test_results, data, _dt, log=log, split_label=split_label)
        return test_results

    def _run_tests(self, hypotheses: "list[Any]", stats_report: "Any", data: "Any",
                   split_label: "str | None", not_rerun: "dict[str, str] | None") -> "list[Any]":
        """Test *hypotheses* against one M2 report and mark each result; nothing is logged."""
        test_results = self.hypothesis_tester.test(
            hypotheses,
            stats_report,
            data,
            protocol=self.protocol,
        )
        for tr in test_results:
            tr.hypothesis.status = tr.status
            if split_label and isinstance(getattr(tr, "evidence", None), dict):
                tr.evidence["split"] = split_label
            if not_rerun:
                _mark_not_rerun(tr, not_rerun)
        return test_results

    def _record_tests(self, cycle: int, test_results: "list[Any]", data: "Any", _dt: float, *,
                      log: bool = True, split_label: "str | None" = None) -> None:
        """Write one cycle's M4 results to the run log and as the cycle's contract payload."""
        if log and self.run_logger:
            # M4 results are logged through the surgery slot.
            for tr in test_results:
                _iv = _make_intervention_result_from_test(tr)
                self.run_logger.log_surgery(
                    cycle, tr.hypothesis, _iv, duration_sec=_dt,
                    validation_cases=data,
                    judge_prompt=getattr(tr, "judge_prompt", None) or None,
                    judge_raw=getattr(tr, "judge_raw", None) or None,
                )
        if log and self.emitter is not None:
            from evalrx.contract.emit import from_test_results

            # M4 has no stage log of its own — it reuses the per-hypothesis
            # surgery slot — so this is the first place the whole verdict set
            # exists as one object a reader can load.
            split = "confirm" if split_label == "confirm_holdout" else "explore"
            self._emit(f"c{cycle}.m4", lambda: from_test_results(
                test_results, trace_id=self.emitter.trace_id, cycle=cycle,
                split=split, duration_sec=_dt,
                stopping_criteria_met=bool(
                    self.hypothesis_tester.stopping_criteria_met(test_results, self.protocol)
                ),
            ))

    def test_on_holdout(
        self,
        hypotheses: "list[Any]",
        confirm: "Any",
        analyzer_names: "list[str]",
        timings: "dict[str, float]",
        *,
        groups: "list[tuple[list[Any], dict[str, dict[str, Any]]]] | None" = None,
    ) -> "tuple[list[Any], str]":
        """The M4 pass — on the held-out confirm split.

        With a confirm split in play this is the ONLY hypothesis test: M3's
        hypotheses are taken straight to data M1/M2/M3 never mined. The same
        analyzers as the last explore cycle are re-run on the confirm split
        (pinned via ``ProbeAgent.probe(analyzers=)`` — a fresh judge selection
        could miss the designated signals); with no names to pin (a reloaded
        run without a stats report) the probe agent selects normally.

        Multiplicity is corrected over the results the hypotheses' tests read,
        not over every signal the re-run analyzers emit: the hypotheses were
        fixed before this split was touched (:func:`correct_over_designated`).

        Returns ``(test_results, status)`` with status ``"confirmed"`` (the
        pass ran on every pinned analyzer), ``"partial"`` (it ran, and at least
        one pinned analyzer gave no result on this split — out of time, failed,
        or filtered — so the hypotheses resting on it are unmeasured here, not
        unreplicated) or ``"failed"`` (the confirm re-probe produced nothing —
        no hypothesis can be verified this run). :attr:`last_holdout` holds the
        detail: the analyzers pinned, the ones not re-run with the reason, and
        the size of the correction family.

        ``groups`` is for a caller that knows which arguments each analyzer was
        called with when a hypothesis was tested: ``[(hypotheses, {analyzer:
        arguments})]``, every hypothesis in one group. Each distinct (analyzer,
        arguments) pair is then run once and each group's hypotheses are tested
        on the results of their own arguments (:meth:`_test_on_holdout_groups`);
        *analyzer_names* is not read.
        """
        if groups:
            return self._test_on_holdout_groups(hypotheses, confirm, groups, timings)
        pinned = [n for n in analyzer_names if not n.startswith("generated:")]
        self.last_holdout = {"analyzers": list(pinned), "not_rerun": {}, "family": None}
        logger.info(
            "M4 (held-out): testing %d hypothesis(es) on the %d-case confirm "
            "split (analyzers: %s)",
            len(hypotheses), len(list(confirm)),
            ", ".join(pinned) or "<probe agent's own selection>",
        )
        # Stamped BEFORE probe() (not just before log_probe below): ProbeAgent
        # tags every model call it makes with whatever current_cycle reads AT
        # CALL TIME, and probe() is where those calls happen. Setting this
        # only right before log_probe(-1, ...) tagged this whole confirm-split
        # re-probe's model calls with the previous explore cycle's number.
        if self.run_logger:
            self.run_logger.current_cycle = -1
        _t0 = time.monotonic()
        if pinned:
            probe_results = self.probe_agent.probe(
                self.model, confirm, protocol=self.protocol,
                prior_hypotheses=hypotheses or None, analyzers=pinned,
            )
        else:
            probe_results = self.probe_agent.probe(
                self.model, confirm, protocol=self.protocol,
                prior_hypotheses=hypotheses or None,
            )
        timings["m4_holdout_m1"] = timings.get("m4_holdout_m1", 0.0) + (
            time.monotonic() - _t0)
        if not probe_results:
            logger.warning(
                "M4 (held-out): the confirm-split re-probe produced no results "
                "— no hypothesis can be verified this run."
            )
            self.last_holdout["not_rerun"] = {n: "produced no result" for n in pinned}
            return [], "failed"
        reasons = dict(getattr(self.probe_agent, "_failed_analyzers", None) or {})
        not_rerun = {n: str(reasons.get(n) or "produced no result")
                     for n in pinned if n not in probe_results}
        if not_rerun:
            logger.warning(
                "M4 (held-out): %d of %d pinned analyzer(s) gave no result on the confirm "
                "split (%s) — the hypotheses resting on them are unmeasured here.",
                len(not_rerun), len(pinned),
                "; ".join(f"{n}: {why}" for n, why in not_rerun.items()),
            )
        self.bridge_signals(probe_results, confirm)
        if self.run_logger:
            self.run_logger.log_probe(
                -1, probe_results,
                schema=getattr(self.probe_agent, "last_schema", None),
                cases=confirm,
            )
        stats_confirm = self.analyze(
            -1, probe_results, confirm, [], timings, confirmatory=True, family_of=hypotheses,
        )
        corrected = getattr(stats_confirm, "corrected_rejections", None) or {}
        self.last_holdout.update(
            not_rerun=not_rerun,
            family=({"n_tested": int(corrected.get("n_tested") or 0),
                     "n_results": int(corrected.get("n_results") or 0)}
                    if corrected.get("family") == "designated" else None),
        )
        results = self.test_hypotheses(-1, hypotheses, stats_confirm, confirm, timings,
                              split_label="confirm_holdout", not_rerun=not_rerun)
        return results, ("partial" if not_rerun else "confirmed")

    def _test_on_holdout_groups(
        self,
        hypotheses: "list[Any]",
        confirm: "Any",
        groups: "list[tuple[list[Any], dict[str, dict[str, Any]]]]",
        timings: "dict[str, float]",
    ) -> "tuple[list[Any], str]":
        """The held-out pass, one run per distinct (analyzer, arguments) pair.

        A judge that calls ``pass_lens`` with ``target="prediction"``, tests a
        hypothesis, then calls it with ``target="gold"`` and tests two more has
        hypotheses that read the same signal names off two different
        measurements. Re-running the analyzer once, with its last arguments,
        tests the first hypothesis on a measurement it was not stated about.

        M1 runs each pair once. M2 runs once per group, on that group's
        results, and M4 tests each group's hypotheses on its own report. The
        correction family is the results the hypotheses' tests read, over all
        groups together. Every M2 report goes to the run log; the contract
        payload ``c-1.m2`` holds the first group's, and ``c-1.m4`` every
        hypothesis's result.
        """
        plan = [(list(members), {n: dict(p or {}) for n, p in settings.items()
                                 if not n.startswith("generated:")})
                for members, settings in groups]
        runs: dict[str, tuple[str, dict[str, Any]]] = {}       # first-use order
        for _members, settings in plan:
            for name, params in settings.items():
                runs.setdefault(_run_key(name, params), (name, params))
        pinned = list(dict.fromkeys(name for name, _params in runs.values()))
        self.last_holdout = {
            "analyzers": pinned, "not_rerun": {}, "family": None,
            "runs": [{"analyzer": name, "params": params} for name, params in runs.values()],
        }
        logger.info(
            "M4 (held-out): testing %d hypothesis(es) on the %d-case confirm split "
            "(%d run(s) of %s, %d group(s) of analyzer arguments)",
            len(hypotheses), len(list(confirm)), len(runs), ", ".join(pinned), len(plan),
        )
        if self.run_logger:
            self.run_logger.current_cycle = -1         # see test_on_holdout
        done: dict[str, Any] = {}
        missing: dict[str, str] = {}
        _t0 = time.monotonic()
        for _members, settings in plan:
            todo = {n: p for n, p in settings.items()
                    if _run_key(n, p) not in done and _run_key(n, p) not in missing}
            if not todo:
                continue
            # exact: the arguments named here and nothing replayed from an earlier call
            results = self.probe_agent.probe(
                self.model, confirm, protocol=self.protocol, prior_hypotheses=hypotheses or None,
                analyzers=list(todo), analyzer_params={n: p for n, p in todo.items() if p} or None,
                exact=True,
            )
            reasons = dict(getattr(self.probe_agent, "_failed_analyzers", None) or {})
            for name, params in todo.items():
                if name in results:
                    done[_run_key(name, params)] = results[name]
                else:
                    missing[_run_key(name, params)] = str(reasons.get(name) or "produced no result")
            if results and self.run_logger:
                self.run_logger.log_probe(
                    -1, results, schema=getattr(self.probe_agent, "last_schema", None), cases=confirm,
                )
        timings["m4_holdout_m1"] = timings.get("m4_holdout_m1", 0.0) + (time.monotonic() - _t0)

        several = {name for name, _params in runs.values()
                   if sum(1 for other, _p in runs.values() if other == name) > 1}
        not_rerun: dict[str, str] = {}
        for key, why in missing.items():
            name, params = runs[key]
            if name in several:
                why = f"with {json.dumps(params, sort_keys=True, default=str)}: {why}"
            not_rerun[name] = f"{not_rerun[name]}; {why}" if name in not_rerun else why
        self.last_holdout["not_rerun"] = not_rerun
        if not done:
            logger.warning(
                "M4 (held-out): the confirm-split re-probe produced no results "
                "— no hypothesis can be verified this run."
            )
            return [], "failed"
        if not_rerun:
            logger.warning(
                "M4 (held-out): %d of %d run(s) gave no result on the confirm split (%s) — "
                "the hypotheses resting on them are unmeasured here.",
                len(missing), len(runs), "; ".join(f"{n}: {why}" for n, why in not_rerun.items()),
            )

        # (hypotheses, M2 report, analyzers without a result, arguments, M2 seconds or None)
        parts: list[tuple[list[Any], Any, dict[str, str], dict[str, dict[str, Any]], "float | None"]] = []
        for members, settings in plan:
            probe_results = {n: done[_run_key(n, p)] for n, p in settings.items()
                             if _run_key(n, p) in done}
            unmet = {n: missing[_run_key(n, p)] for n, p in settings.items()
                     if _run_key(n, p) in missing}
            if not probe_results:                   # every run of this group is missing
                parts.append((members, _report_without_results(repr(self.model)), unmet, settings, None))
                continue
            _t1 = time.monotonic()
            self.bridge_signals(probe_results, confirm)
            cap = getattr(self.stats_agent, "_max_signal_tools", None)
            if cap is not None:
                # M2 tests its highest-ranked signals up to a cap, and the ranking is
                # made on these cases: a signal a hypothesis named can fall below it.
                # Every signal of the group's analyzers is tested here; the family the
                # correction runs over is the named results, so the others cost nothing.
                self.stats_agent._max_signal_tools = max(int(cap), _n_signals(probe_results, confirm))
            try:
                report = self.stats_agent.analyze(
                    probe_results, model_name=repr(self.model), protocol=self.protocol,
                    data=confirm, extra_figures=[], confirmatory=True,
                )
            finally:
                if cap is not None:
                    self.stats_agent._max_signal_tools = cap
            _dt = time.monotonic() - _t1
            timings["m2"] = timings.get("m2", 0.0) + _dt
            if len(plan) > 1 and isinstance(getattr(report, "evidence_chain", None), list):
                report.evidence_chain.insert(0, "Held-out group, analyzer arguments: " + (
                    "; ".join(f"{n} {json.dumps(p, sort_keys=True, default=str)}"
                              for n, p in settings.items()) or "none"))
            parts.append((members, report, unmet, settings, _dt))
        corrected = correct_over_designated_groups(
            self.hypothesis_tester,
            [(members, report) for members, report, _unmet, _settings, dt in parts if dt is not None]) or {}
        self.last_holdout["family"] = (
            {"n_tested": int(corrected.get("n_tested") or 0),
             "n_results": int(corrected.get("n_results") or 0)}
            if corrected.get("family") == "designated" else None)
        emitted = False
        for _members, report, _unmet, _settings, dt in parts:
            if dt is not None:
                self._record_stats(-1, report, dt, emit=not emitted)
                emitted = True

        _t2 = time.monotonic()
        tested: dict[int, Any] = {}
        for members, report, unmet, settings, _dt_m2 in parts:
            for tr in self._run_tests(members, report, confirm, "confirm_holdout", unmet):
                _note_analyzer_params(tr, settings)
                tested[id(tr.hypothesis)] = tr
        results = [tested[id(h)] for h in hypotheses if id(h) in tested]
        _dt4 = time.monotonic() - _t2
        timings["m4"] = timings.get("m4", 0.0) + _dt4
        self._record_tests(-1, results, confirm, _dt4, split_label="confirm_holdout")
        return results, ("partial" if not_rerun else "confirmed")


def _n_signals(probe_results: "dict[str, Any]", data: Any) -> int:
    """How many per-case signals M2 would see in *probe_results* (0 when that cannot be told)."""
    try:
        from evalrx.analysis.stats_tools import build_stats_input

        return len(build_stats_input(probe_results, data).per_case)
    except Exception as exc:  # the count only widens a cap; never sink the pass on it
        logger.debug("held-out pass: could not count the signals to test: %s", exc)
        return 0


def _run_key(name: str, params: "dict[str, Any] | None") -> str:
    """One analyzer call as a key: the same name and arguments are the same run."""
    return f"{name} {json.dumps(params or {}, sort_keys=True, default=str)}"


def _report_without_results(model_name: str) -> "Any":
    """An M2 report for hypotheses none of whose analyzers gave a result.

    It carries one entry that measured nothing. With no entry at all the tester
    takes the path for a run that has no M2, and may judge a hypothesis on the
    labels alone; with this one a named signal is found missing, which it is.
    """
    from evalrx.analysis.stats_agent import StatsAnalysisReport
    from evalrx.analysis.stats_tools import StatsToolResult

    why = "No analyzer of this group gave a result on the held-out cases."
    return StatsAnalysisReport(
        model_name=model_name, findings=[], severity="none", narrative="", raw_results={},
        conclusion=why, stats_results=[StatsToolResult(tool="not_measured", ok=False, summary=why)],
    )


def _note_analyzer_params(test_result: "Any", settings: "dict[str, dict[str, Any]]") -> None:
    """Record on a held-out result the arguments its analyzers were run with."""
    evidence = getattr(test_result, "evidence", None)
    if not isinstance(evidence, dict):
        return
    cited = [str(evidence.get("signal") or ""), *(str(d) for d in evidence.get("designated") or [])]
    used = {name: settings[name] for name in (c.split(".", 1)[0] for c in cited) if name in settings}
    if used:
        evidence["analyzer_params"] = used


def correct_over_designated(tester: "Any", hypotheses: "list[Any]", stats_report: "Any") -> "dict[str, Any] | None":
    """Correct a held-out M2 report over the results the hypotheses' tests read.

    ``StatsAgent.analyze`` corrects over every result it computed. On the split
    the hypotheses were mined from that is the family: any of those signals
    could have become a hypothesis. On held-out cases the hypotheses are fixed
    beforehand and each names what decides it, so those comparisons are the
    ones at stake; the other signals the re-run analyzers emit are not being
    tested. On babyvision_choice / TML-d24-varloop the held-out pass corrected
    21 results for 8 hypotheses that named 6 of them.

    The results outside the family keep the verdict of the all-results
    correction, which is kept under ``all_results``. Returns the new
    ``corrected_rejections`` (set on the report), or ``None`` when nothing was
    changed: a tester that cannot say what it reads, or hypotheses that name no
    measured result.
    """
    return correct_over_designated_groups(tester, [(hypotheses, stats_report)])


def correct_over_designated_groups(
    tester: "Any", parts: "list[tuple[list[Any], Any]]",
) -> "dict[str, Any] | None":
    """:func:`correct_over_designated` for hypotheses tested on several M2 reports.

    *parts* is ``[(hypotheses, the report their tests read)]``. The family is
    the results those tests read in all the reports together: one correction,
    not one per report. A result two groups both read is counted once per
    group. Each report's ``corrected_rejections`` is set to the joint result,
    with its own all-results correction under ``all_results``.
    """
    pick = getattr(tester, "designated_results", None)
    if pick is None:
        return None
    reports = [(report, list(getattr(report, "stats_results", None) or [])) for _h, report in parts]
    family = [result for (hypotheses, _report), (_r, results) in zip(parts, reports) if results
              for result in pick(hypotheses, results)]
    if not family:
        return None
    from evalrx.analysis.stats_tools import fdr_correct

    n_results = sum(len(results) for _report, results in reports)
    joint = fdr_correct(family)
    joint.update(family="designated", n_results=n_results)
    survivors = ", ".join(joint.get("rejected_result_keys") or []) or "none"
    where = f"of {n_results}" + (f" in {len(parts)} groups of analyzer arguments" if len(parts) > 1 else "")
    for report, _results in reports:
        before = dict(getattr(report, "corrected_rejections", None) or {})
        report.corrected_rejections = {**joint, "all_results": before}
        chain = getattr(report, "evidence_chain", None)
        if isinstance(chain, list):
            chain[:] = [line for line in chain if not str(line).startswith("FDR (")]
            chain.append(
                f"FDR ({joint.get('method') or 'none'}, over the {joint.get('n_tested', 0)} "
                f"result(s) the hypotheses' tests name, {where}) survivors: {survivors}"
            )
    return reports[0][0].corrected_rejections


def _mark_not_rerun(test_result: "Any", not_rerun: "dict[str, str]") -> None:
    """Say on a held-out verdict that its designated signal's analyzer gave no result here."""
    evidence = getattr(test_result, "evidence", None)
    if not isinstance(evidence, dict) or not str(evidence.get("routed_by") or "").endswith("_unmet"):
        return
    missing = {name: not_rerun[name]
               for name in (str(d).split(".", 1)[0] for d in evidence.get("designated") or [])
               if name in not_rerun}
    if not missing:
        return
    evidence["not_rerun"] = missing
    test_result.verdict = (
        "designated evidence not measured on the held-out cases: "
        + "; ".join(f"{name} gave no result ({why})" for name, why in missing.items())
        + " — unmeasured here, not unreplicated"
    )


def finalize_confirmatory_stats(stats_report: "Any") -> None:
    """Promote a descriptive (analysis-phase) stats report to confirmatory.

    The analysis phase runs M2 with the e-BH validity verdict DEFERRED
    (``descriptive_only=True``). The confirm phase recomputes e-BH FDR
    correction over the report's stats results so M4 and the report see
    the family-level reject decision. No-op when already confirmatory."""
    if stats_report is None:
        return
    corr = getattr(stats_report, "corrected_rejections", None) or {}
    if getattr(stats_report, "descriptive_only", False) or corr.get("deferred"):
        from evalrx.analysis.stats_tools import fdr_correct

        stats_report.corrected_rejections = fdr_correct(
            list(getattr(stats_report, "stats_results", None) or [])
        )
        stats_report.descriptive_only = False


def _diagnose_with_optional_context(
    diag_agent: "Any", stats_report: "Any", prior_cycles: "Any", explore_context: "Any | None",
    failure_modes: "Any | None" = None, cases: "Any | None" = None,
) -> "Any":
    """Call ``diag_agent.diagnose`` passing ``explore_context``/``failure_modes``/
    ``cases`` only when the agent accepts them, so custom/legacy diagnosis
    agents keep working unchanged. ``cases`` (the explore-split batch M1/M2
    ran on) only feeds the critic's label summary -- never the proposer."""
    import inspect as _inspect

    kwargs: dict[str, Any] = {"prior_cycles": prior_cycles or None}
    optional = {"explore_context": explore_context, "failure_modes": failure_modes,
                "cases": cases}
    if any(v is not None for v in optional.values()):
        params: "Mapping[str, _inspect.Parameter]"
        try:
            params = _inspect.signature(diag_agent.diagnose).parameters
        except (TypeError, ValueError):
            params = {}
        for name, value in optional.items():
            if value is not None and name in params:
                kwargs[name] = value
    return diag_agent.diagnose(stats_report, **kwargs)
