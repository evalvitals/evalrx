"""JudgePolicy — a judge picks each next stage of a VLDiagnoseLoop run.

By default ``VLDiagnoseLoop`` runs M1->M2->M3->M4 in a fixed cycle
(``FixedOrderPolicy``). Given ``policy=JudgePolicy(judge)``, the same loop
instead asks the judge, one tool
call at a time, what to do next — probe, run stats, explore the raw data,
propose hypotheses, test one, fix, or stop. The stages, the confirm split and
the post-loop run_m5/run_fix discipline stay the loop's own. The host, not the
judge, enforces call caps, tool preconditions, and the pre-registered stopping
discipline (no declaring success without a tested, supported,
protocol-consistent hypothesis).

Every M4 the judge calls reads the explore split, the data the hypotheses were
mined from. With ``confirm_on_holdout`` the policy adds one pass after the judge
stops: each hypothesis is tested once more on cases nothing in the run has read,
and those verdicts are the run's.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from evalrx.eval_agent.loop.judge.actions import decide
from evalrx.eval_agent.loop.judge.board import BudgetState, EvidenceBoard
from evalrx.eval_agent.loop.judge.tools import ToolRegistry, build_default_registry
from evalrx.eval_agent.loop.metadata import _data_provenance
from evalrx.eval_agent.loop.report import STOPPED_BY_DIAG_ERROR, AutoDiagnoseReport
from evalrx.eval_agent.loop.state import RunState

if TYPE_CHECKING:
    from evalrx.core.case import CaseBatch
    from evalrx.eval_agent.loop.diagnose import VLDiagnoseLoop

logger = logging.getLogger(__name__)

_MAX_INVALID_STREAK = 3


def _protocol_summary(protocol: "Any | None") -> str:
    if protocol is None:
        return ""
    bits = [f"description: {getattr(protocol, 'description', '')}"]
    domain = getattr(protocol, "task_domain", None)
    if domain:
        bits.append(f"task_domain: {domain}")
    patterns = getattr(protocol, "failure_patterns", None)
    if patterns:
        bits.append(f"failure_patterns: {patterns}")
    return "\n".join(bits)


class JudgePolicy:
    """Next-step policy for :class:`~evalrx.eval_agent.loop.diagnose.VLDiagnoseLoop`.

    Args:
        judge:            Judge that decides the next action each turn (e.g.
                          ``ClaudeModel()`` / ``AgyModel()``).
        max_actions:      Hard cap on decision turns (default 12).
        time_budget_sec:  Wall-clock cap for the whole run (0 = unlimited).
        registry_factory: ``(loop, run_state) -> ToolRegistry`` in place of
                          :func:`build_default_registry` (e.g. to withhold
                          the repair tools).
        confirm_on_holdout: After the judge stops, test every proposed
                          hypothesis once on held-out cases: the loop's external
                          validation set when it has one, else its confirm
                          split. Only the analyzers the hypotheses' tests read
                          are run there, with the arguments the judge called
                          them with. The held-out verdicts become the report's
                          (``all_test_results``, ``verified_hypotheses``,
                          ``resolved``); the explore ones are kept in
                          ``explore_test_results``. Off by default: a run that
                          goes on to repair needs its confirm split unread for
                          the frozen candidate.

    The loop's ``explorer`` (when set) becomes the ``explore_data`` tool
    instead of running in every cycle.
    """

    def __init__(
        self,
        judge: Any,
        *,
        max_actions: int = 12,
        time_budget_sec: float = 0.0,
        registry_factory: "Any | None" = None,
        confirm_on_holdout: bool = False,
    ) -> None:
        if judge is None:
            raise ValueError("JudgePolicy needs a decision judge, e.g. ClaudeModel() or AgyModel().")
        self.judge = judge
        self.max_actions = max_actions
        self.time_budget_sec = time_budget_sec
        self.registry_factory = registry_factory
        self.confirm_on_holdout = bool(confirm_on_holdout)

    def run(self, loop: "VLDiagnoseLoop", data: "CaseBatch",
            timings: dict[str, float]) -> AutoDiagnoseReport:
        """Drive the judge-decided action loop to a stop or a budget limit."""
        explore, confirm = loop._split_explore_confirm(data)
        original_data = data
        if confirm is not None:
            data = explore

        # run_start's judge is the M3 *stage* judge; the decision judge is
        # recorded separately so the report shows who is actually deciding.
        loop._start_run_log(
            data, "JudgePolicy", confirm=confirm,
            extra={"decision_judge": repr(self.judge), "max_actions": self.max_actions},
        )

        board = EvidenceBoard(
            protocol_summary=_protocol_summary(loop.protocol),
            data_summary=_data_provenance(data),
            budget=BudgetState(
                max_actions=self.max_actions,
                token_budget=loop.token_budget,
                time_budget_sec=self.time_budget_sec,
            ),
        )
        board.budget.start()

        state = RunState(original_data=original_data, data=data, stages=loop.stages(),
                         timings=timings, judge=self.judge)
        registry: ToolRegistry = (
            self.registry_factory(loop, state)
            if self.registry_factory is not None
            else build_default_registry(loop, state)
        )

        stopped_by = "max_actions"
        invalid_streak = 0
        step = 0
        while True:
            reason = board.budget.exhausted()
            if reason:
                stopped_by = reason
                break

            action = decide(self.judge, board, registry, run_logger=loop.run_logger, step=step)
            board.budget.actions_taken += 1
            invalid_streak = 0 if action.valid else invalid_streak + 1

            outcome = registry.dispatch(action, board)
            board.action_log.append({
                "step": step, "tool": action.tool, "params": action.params,
                "ok": outcome.ok, "summary": outcome.summary,
            })
            if loop.run_logger is not None:
                loop.run_logger.log_agent_tool(
                    step, tool=action.tool, ok=outcome.ok,
                    summary=outcome.summary, error=outcome.error,
                )

            if action.tool == "stop" and outcome.ok:
                stopped_by = "agent_stop"
                step += 1
                break

            if invalid_streak >= _MAX_INVALID_STREAK:
                logger.warning(
                    "JudgePolicy: %d consecutive invalid actions — stopping.",
                    invalid_streak,
                )
                stopped_by = "invalid_actions"
                step += 1
                break

            step += 1

        if state.diagnosis_failed:
            stopped_by = STOPPED_BY_DIAG_ERROR
        explore_results = list(state.all_test_results)
        m4_holdout = None
        if self.confirm_on_holdout and not state.diagnosis_failed:
            m4_holdout = self._confirm(loop, state, confirm, timings)
        holdout_detail = dict(getattr(state.stages, "last_holdout", None) or {}) if m4_holdout else {}
        verified = loop.hypothesis_tester.best_hypotheses(state.all_test_results)
        return AutoDiagnoseReport(
            cycles=step,
            resolved=bool(verified),
            stopped_by=stopped_by,
            verified_hypotheses=verified,
            final_hypotheses=state.all_hypotheses,
            all_test_results=state.all_test_results,
            explore_test_results=explore_results if m4_holdout is not None else [],
            final_stats_report=state.stats_report,
            m4_holdout=m4_holdout,
            m4_holdout_detail=holdout_detail,
            store=loop.store,
            _run_id=loop._run_id,
        )

    def _confirm(self, loop: "VLDiagnoseLoop", state: RunState, confirm: "CaseBatch | None",
                 timings: dict[str, float]) -> "str | None":
        """The held-out M4 pass; replaces ``state.all_test_results`` when it runs.

        Returns the pass's status (``"confirmed"`` / ``"partial"`` / ``"failed"``,
        see :meth:`Stages.test_on_holdout`), or ``None`` when there was nothing
        to run it on or with: no held-out cases, no hypothesis, or no hypothesis
        whose test reads a measured signal.
        """
        target = loop.val_data if loop.val_data is not None else confirm
        if target is None or not state.all_hypotheses:
            return None
        groups = holdout_groups(loop.hypothesis_tester, state.all_hypotheses, state.stats_report,
                                state.probe_results, state.hypothesis_params, state.probe_params,
                                state.hypothesis_reports)
        names = list(dict.fromkeys(name for _members, settings in groups for name in settings))
        if not names:
            logger.info("JudgePolicy: no hypothesis names measured evidence; nothing to confirm on held-out cases")
            return None
        explore_status = {id(tr.hypothesis): tr.status.value for tr in state.all_test_results}
        measured = {id(tr.hypothesis) for tr in state.all_test_results
                    if _routed_by(tr) not in ("", "no_test_signal", "test_signal_unmet")}
        agent = state.stages.probe_agent
        budget = getattr(agent, "time_budget_sec", 0.0)
        # one probe call runs a group's analyzers, where the judge spread them over
        # several: each analyzer gets what one of those calls was allowed
        if budget:
            agent.time_budget_sec = budget * max(len(settings) for _members, settings in groups)
        try:
            results, status = state.stages.test_on_holdout(
                state.all_hypotheses, target, names, timings, groups=groups)
        finally:
            if budget:
                agent.time_budget_sec = budget
        for tr in results:
            if isinstance(getattr(tr, "evidence", None), dict):
                tr.evidence["explore_status"] = explore_status.get(id(tr.hypothesis))
        # a hypothesis tested on a measured signal before, with no result for that
        # signal here: the pass is not complete, whichever step lost the signal
        from evalrx.eval_agent.hypothesis import hypothesis_id

        unmeasured = {
            hypothesis_id(tr.hypothesis): str(getattr(tr.hypothesis, "test_signal", "") or "")
            for tr in results
            if _routed_by(tr) == "test_signal_unmet" and id(tr.hypothesis) in measured}
        if unmeasured and isinstance(getattr(state.stages, "last_holdout", None), dict):
            state.stages.last_holdout["unmeasured"] = unmeasured
            if status == "confirmed":
                status = "partial"
            logger.warning(
                "JudgePolicy: %d hypothesis(es) measured on the explore split have no result for "
                "their signal on the held-out cases: %s", len(unmeasured),
                "; ".join(f"{h}: {s}" for h, s in unmeasured.items()))
        state.all_test_results = list(results)
        return status


def _routed_by(test_result: Any) -> str:
    evidence = getattr(test_result, "evidence", None)
    return str(evidence.get("routed_by") or "") if isinstance(evidence, dict) else ""


def holdout_groups(
    tester: Any, hypotheses: "list[Any]", stats_report: Any, probe_results: "dict[str, Any]",
    params_of: "dict[int, dict[str, dict[str, Any]]]", latest: "dict[str, dict[str, Any]]",
    reports_of: "dict[int, Any] | None" = None,
) -> "list[tuple[list[Any], dict[str, dict[str, Any]]]]":
    """*hypotheses* grouped by the arguments their analyzers were called with.

    Each group is ``(hypotheses, {analyzer: arguments})``: the analyzers those
    hypotheses' tests read (:func:`designated_analyzers`), with the arguments
    in force when each hypothesis was tested (*params_of*, by ``id()``; *latest*
    for one never recorded). A hypothesis joins the first group that does not
    call one of its analyzers with other arguments, so a run in which no
    analyzer was called twice differently has one group. A hypothesis that
    names no measured signal goes where it fits first; it needs no run.

    What a hypothesis's test read is asked of the M2 report it was tested on
    (*reports_of*, by ``id()``), and of *stats_report*, the run's last, only
    when that one names nothing: M2 tests a capped number of signals, and a
    later report over more analyzers can leave an earlier hypothesis's out.
    """
    groups: list[tuple[list[Any], dict[str, dict[str, Any]]]] = []
    for hypothesis in hypotheses:
        used = params_of.get(id(hypothesis))
        if used is None:
            used = latest
        own = (reports_of or {}).get(id(hypothesis))
        found = designated_analyzers(tester, [hypothesis], own, probe_results) if own is not None else []
        if not found:
            found = designated_analyzers(tester, [hypothesis], stats_report, probe_results)
        wanted = {name: dict(used.get(name) or {}) for name in found}
        for members, settings in groups:
            if all(settings.get(name, params) == params for name, params in wanted.items()):
                members.append(hypothesis)
                settings.update(wanted)
                break
        else:
            groups.append(([hypothesis], wanted))
    return groups


def designated_analyzers(tester: Any, hypotheses: "list[Any]", stats_report: Any,
                         probe_results: "dict[str, Any]") -> "list[str]":
    """The analyzers whose results M4 reads for *hypotheses*, in first-use order.

    A judge-driven run calls a dozen probes and its hypotheses rest on a few of
    them; the held-out pass re-runs those few. A per-case signal names its
    analyzer (``analyzer.signal``); a strategy contrast is traced to the
    analyzers whose findings carry that strategy.
    """
    from evalrx.eval_agent.stages.hypothesis_tester import _tool_signal

    stats_results = list(getattr(stats_report, "stats_results", None) or [])
    by_strategy: dict[str, list[str]] = {}
    for name, result in (probe_results or {}).items():
        for strategy in (getattr(result, "findings", None) or {}).get("by_strategy") or {}:
            if str(strategy).lower() != "baseline":  # every contrast has one; it names no analyzer
                by_strategy.setdefault(str(strategy).lower(), []).append(name)
    names: list[str] = []
    for hypothesis in hypotheses:
        relevant, _global, _routed_by = tester._select_results(hypothesis, stats_results)
        for result in relevant:
            signal = _tool_signal(result)
            found = [signal.split(".", 1)[0]] if "." in signal else []
            for strategy in (getattr(result, "config", None) or {}).get("strategies") or []:
                found += by_strategy.get(str(strategy).lower(), [])
            for name in found:
                if name in (probe_results or {}) and name not in names:
                    names.append(name)
        if not relevant:
            # the signal the hypothesis names, with no result in this report: its
            # analyzer ran, and the held-out pass can measure what this report left out
            named = str(getattr(hypothesis, "test_signal", "") or "")
            name = named.split(".", 1)[0] if "." in named else ""
            if name in (probe_results or {}) and name not in names:
                names.append(name)
    return names
