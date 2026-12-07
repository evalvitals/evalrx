"""``--confirm-hypotheses``: when the judge-driven run ends with a held-out M4 pass.

On by default exactly where nothing else reads CONFIRM (``--skip-fix``); a run that
repairs keeps CONFIRM for the frozen candidate.
"""
from __future__ import annotations

import pytest

from evalrx.benchmark import runner
from evalrx.benchmark.run import build_parser
from tests.test_benchmark.test_runner_run import Cell


@pytest.fixture
def cell(monkeypatch, tmp_path):
    return Cell(monkeypatch, tmp_path)


def _args(*flags):
    return build_parser().parse_args(["--modality", "llm", "--model", "gemini-3.6-flash",
                                      "--dataset", "bbh_causal_judgement", *flags])


@pytest.mark.parametrize("flags, expected", [
    ((), False),                                                   # a run that repairs
    (("--skip-fix",), True),                                       # nothing else reads CONFIRM
    (("--skip-fix", "--no-confirm-hypotheses"), False),
    (("--skip-fix", "--confirm-split", "0"), False),               # no CONFIRM to read
    (("--skip-fix", "--diagnosis-mode", "fixed"), False),          # the fixed order has --held-out
    (("--confirm-hypotheses", "--skip-fix"), True),
])
def test_when_the_pass_runs(flags, expected):
    assert runner._confirm_hypotheses(_args(*flags)) is expected


@pytest.mark.parametrize("flags, message", [
    (("--confirm-hypotheses",), "reserves for the"),
    (("--confirm-hypotheses", "--skip-fix", "--confirm-split", "0"), "needs CONFIRM cases"),
    (("--confirm-hypotheses", "--skip-fix", "--diagnosis-mode", "fixed"), "judge-driven route"),
])
def test_asking_for_it_where_it_cannot_run_stops_the_run(flags, message):
    with pytest.raises(SystemExit, match=message):
        runner._confirm_hypotheses(_args(*flags))


def test_the_policy_and_the_log_carry_the_choice(cell):
    cell.run("--skip-fix")
    assert cell.loop.policy.confirm_on_holdout is True and cell.config()["confirm_hypotheses"] is True
    summary = cell.read("summary.json")
    assert summary["m4_holdout"] is None and summary["m4_holdout_not_rerun"] == {} and summary["m4_holdout_unmeasured"] == {} and summary["n_contested"] == 0   # the stubbed loop ran no pass


def test_a_repairing_run_keeps_confirm_unread(cell):
    cell.run()
    assert cell.loop.policy.confirm_on_holdout is False and cell.config()["confirm_hypotheses"] is False
