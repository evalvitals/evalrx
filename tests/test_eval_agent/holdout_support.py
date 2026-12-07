"""What the tests of the held-out M4 pass build their cases from."""
from __future__ import annotations

from typing import Any

from evalrx.analysis.stats_agent import StatsAnalysisReport
from evalrx.analysis.stats_tools import StatsToolResult
from evalrx.core.case import CaseBatch, FailureCase, Inputs, Label
from evalrx.eval_agent import ExperimentProtocol, Hypothesis, HypothesisTester, VLDiagnoseLoop
from tests.conftest import FakeModel


def hyp(signal: "str | None", expected: str = "lower_on_failures", *, design: str = "d") -> Hypothesis:
    """A hypothesis whose test reads *signal* (``""``: stated as not testable; ``None``: not stated)."""
    return Hypothesis(statement=f"A claim about {signal or design}.", target_model="m", predicted_failure_mode="m",
                      test_design=design, test_signal=signal, expected_association=expected)


def signal(name: str, effect: float = 0.4, p: "float | None" = None) -> StatsToolResult:
    """An M2 result for one per-case signal; with *p*, one the BH correction can rank."""
    extra: dict[str, Any] = {} if p is None else {
        "p_value": p, "correction_family": "bh", "analysis_key": f"signal_label_assoc:{name}"}
    return StatsToolResult(tool="signal_label_assoc", ok=True, effect=effect, ci=(effect - 0.1, effect + 0.1),
                           reject=True, config={"signal": name}, summary=f"signal '{name}' vs FAIL", **extra)


def report(*results: StatsToolResult, **fields: Any) -> StatsAnalysisReport:
    return StatsAnalysisReport(model_name="m", findings=[], severity="none", narrative="", raw_results={},
                               conclusion="c", stats_results=list(results), **fields)


def batch(n: int = 24) -> CaseBatch:
    """*n* cases, the first half failing."""
    return CaseBatch([FailureCase(id=f"c{i}", inputs=Inputs(prompt=f"q{i}"),
                                  label=Label.FAIL if i < n // 2 else Label.PASS) for i in range(n)])


def stages_of(probe: Any) -> Any:
    """The stage runner of a loop whose M1 is *probe*; M2 and M4 are the real ones."""
    loop = VLDiagnoseLoop(model=FakeModel(), protocol=ExperimentProtocol(description="held-out pass"),
                          probe_agent=probe, hypothesis_tester=HypothesisTester())
    return loop.stages()
